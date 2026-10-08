// numpy 2.5.0 (Apple Accelerate) BLAS 调度逐位复刻 wrapper。
// 参数化依据：cpp/replay/tests/spike_dgemm.cpp（11/11 BITWISE）+ spike_l3.cpp A 组（34/34）。
//
// GEMM bF 路径（引擎内全部 GEMM 的形态：A C 连续 × B 逻辑 F 连续，如 Ps @ Wp.T、g @ Ct）：
//   cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, m, n, ka,
//               A, lda=ka, B, ldb=n, 0.0, Ccol, ldc=m)
//   其中 A 为行主 (m,ka)，B 为"逻辑 (ka,n) 矩阵的行主序列化"（等价 numpy B.tobytes()，
//   probe_numpy_semantics.py 即以此 dump），输出 Ccol 列主 (m,n) 再转行主。
// GEMV：cblas_dgemv(CblasRowMajor, CblasNoTrans, nr, d, 1.0, M, lda=d, v, 1, 0.0, y, 1)。
// ddot：cblas_ddot(d, a, 1, b, 1)。
//
// 编译必须带 -ffp-contract=off（禁 FMA 融合，否则逐位漂移）。
#pragma once

#include <Accelerate/Accelerate.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

// S = A @ B；A 行主 (m,ka)，B 行主逻辑 (ka,n)，输出行主 (m,n) 写入 S_row。
// scratch_col: 长度 ≥ m*n 的工作缓冲（列主结果），调用方复用以免反复分配。
inline void np_gemm_bF(const double* A, const double* B, int64_t m, int64_t ka, int64_t n,
                       double* S_row, double* scratch_col) {
    cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, (int)m, (int)n, (int)ka,
                1.0, A, (int)ka, B, (int)n, 0.0, scratch_col, (int)m);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++)
            S_row[(size_t)i * n + j] = scratch_col[(size_t)j * m + i];
}

// S = A @ B，输出保留列主 (m,n)（ldc=m），不做清零/转置（beta=0 全覆盖写）。
inline void np_gemm_col(const double* A, const double* B, int64_t m, int64_t ka, int64_t n,
                        double* S_col) {
    cblas_dgemm(CblasColMajor, CblasTrans, CblasTrans, (int)m, (int)n, (int)ka,
                1.0, A, (int)ka, B, (int)n, 0.0, S_col, (int)m);
}

// ---- 小 d 专用融合 argmax 核（init/relabel 的 (n,d)@(d,k) 是 HTRU 主瓶颈）----
// Accelerate dgemm 在收缩维=小常数时实测仅 ~30 GFLOPS 且分块调用有固定开销；
// 自定义核消除输出物化与调用开销：Bc (k,d) 候选主序 + 候选 tile 常驻 L1 +
// 4 行 ILP 展开 + 行分块多线程（行间独立，结果与线程数无关 → 逐位确定）。
// 逐位依据：点积按 t=0..d-1 顺序累加（-ffp-contract=off 禁 FMA/重结合，
// 循环展开不改链序），与 Accelerate 路径的逐位一致性由全 6 集全链 diff 实证。
template <int DD>
static void p4_amx_rows(const double* A, const double* Bc, int64_t k,
                        int64_t i0, int64_t i1, int64_t* arg, double* mx) {
    const int64_t TB = 512;
    for (int64_t j0 = 0; j0 < k; j0 += TB) {
        const int64_t jc = (k - j0 < TB) ? (k - j0) : TB;
        const double* cbase = Bc + (size_t)j0 * DD;
        int64_t i = i0;
        for (; i + 4 <= i1; i += 4) {
            const double* ar[4] = {A + (size_t)i * DD, A + (size_t)(i + 1) * DD,
                                   A + (size_t)(i + 2) * DD, A + (size_t)(i + 3) * DD};
            double best[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            int64_t bj[4] = {0, 0, 0, 0};
            const double* c = cbase;
            for (int64_t jj = 0; jj < jc; jj++, c += DD) {
                double s[4];
                for (int r = 0; r < 4; r++) {
                    double acc = ar[r][0] * c[0];
                    for (int t = 1; t < DD; t++) acc += ar[r][t] * c[t];
                    s[r] = acc;
                }
                for (int r = 0; r < 4; r++)
                    if (s[r] > best[r]) { best[r] = s[r]; bj[r] = j0 + jj; }
            }
            for (int r = 0; r < 4; r++)
                if (best[r] > mx[i + r]) { mx[i + r] = best[r]; arg[i + r] = bj[r]; }
        }
        for (; i < i1; i++) {
            const double* a = A + (size_t)i * DD;
            double best = -INFINITY;
            int64_t bg = 0;
            const double* c = cbase;
            for (int64_t jj = 0; jj < jc; jj++, c += DD) {
                double acc = a[0] * c[0];
                for (int t = 1; t < DD; t++) acc += a[t] * c[t];
                if (acc > best) { best = acc; bg = j0 + jj; }
            }
            if (best > mx[i]) { mx[i] = best; arg[i] = bg; }
        }
    }
}

static void p4_amx_rows_dyn(const double* A, const double* Bc, int64_t d, int64_t k,
                            int64_t i0, int64_t i1, int64_t* arg, double* mx) {
    const int64_t TB = 512;
    for (int64_t j0 = 0; j0 < k; j0 += TB) {
        const int64_t jc = (k - j0 < TB) ? (k - j0) : TB;
        const double* cbase = Bc + (size_t)j0 * d;
        for (int64_t i = i0; i < i1; i++) {
            const double* a = A + (size_t)i * d;
            double best = -INFINITY;
            int64_t bg = 0;
            const double* c = cbase;
            for (int64_t jj = 0; jj < jc; jj++, c += d) {
                double acc = a[0] * c[0];
                for (int64_t t = 1; t < d; t++) acc += a[t] * c[t];
                if (acc > best) { best = acc; bg = j0 + jj; }
            }
            if (best > mx[i]) { mx[i] = best; arg[i] = bg; }
        }
    }
}

// 融合 argmax：S = A@B 的 (n,k) 输出不物化，直接折叠出行 argmax/最大值。
// A 行主 (n,d)；B 为逻辑 (d,k) 行主序列化（Ct 形态）。
// P4_AMX_THREADS：核内线程数覆盖（0=auto min(hc,8)）。trial 间并行驱动置 1，
// 避免每 trial 的 GEMM 各 spawn 线程造成 N×8 线程超订阅。
extern int64_t P4_AMX_THREADS;
inline void np_gemm_argmax_dN(const double* A, const double* B, int64_t n, int64_t d,
                              int64_t k, int64_t* arg, double* mx) {
    // Bc (k,d)：Bc[j*d+t] = B[t*k+j]（候选主序，每候选系数连续）
    std::vector<double> Bc((size_t)k * d);
    for (int64_t t = 0; t < d; t++)
        for (int64_t j = 0; j < k; j++)
            Bc[(size_t)j * d + t] = B[(size_t)t * k + j];
    for (int64_t i = 0; i < n; i++) { mx[i] = -INFINITY; arg[i] = 0; }
    int64_t nth;
    if (P4_AMX_THREADS > 0) nth = P4_AMX_THREADS;
    else {
        unsigned hc = std::thread::hardware_concurrency();
        nth = (int64_t)(hc ? hc : 1);
        if (nth > 8) nth = 8;
    }
    int64_t chunk = ((n + nth - 1) / nth + 7) / 8 * 8;   // 8 对齐，4 行展开不跨界
    auto run_range = [&](int64_t i0, int64_t i1) {
        switch (d) {
        case 1: p4_amx_rows<1>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 2: p4_amx_rows<2>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 3: p4_amx_rows<3>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 4: p4_amx_rows<4>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 5: p4_amx_rows<5>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 6: p4_amx_rows<6>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 7: p4_amx_rows<7>(A, Bc.data(), k, i0, i1, arg, mx); break;
        case 8: p4_amx_rows<8>(A, Bc.data(), k, i0, i1, arg, mx); break;
        default: p4_amx_rows_dyn(A, Bc.data(), d, k, i0, i1, arg, mx); break;
        }
    };
    std::vector<std::thread> ths;
    for (int64_t t = 0; t < nth; t++) {
        int64_t i0 = t * chunk;
        if (i0 >= n) break;
        int64_t i1 = std::min(n, i0 + chunk);
        if (t + 1 < nth)
            ths.emplace_back(run_range, i0, i1);
        else
            run_range(i0, i1);
    }
    for (auto& th : ths) th.join();
}

// 融合分块 argmax：S = A @ B 的 (n,k) 大输出不物化，按候选块 (n_block, tb) 计算，
// 块输出常驻 L2/L3，argmax 即时折叠进全局 (arg,mx)。
// 逐位等价依据：①块 j 升序处理 + 严格 > 首现保留 = np_argmax_col 语义；
// ②tile GEMM 与全量 GEMM 逐位一致性由 spike 验证（收缩维 d=8 的点积序不随形状变）。
// A 行主 (n,ka)；B 为逻辑 (ka,k) 行主序列化（Ct 形态）。
inline void np_gemm_argmax_col(const double* A, const double* B, int64_t n, int64_t ka,
                               int64_t k, int64_t* arg, double* mx) {
    np_gemm_argmax_dN(A, B, n, ka, k, arg, mx);
}

// y = M @ v；M 行主 (nr,d)，v (d,)
inline void np_gemv(const double* M, const double* v, int64_t nr, int64_t d, double* y) {
    cblas_dgemv(CblasRowMajor, CblasNoTrans, (int)nr, (int)d, 1.0,
                M, (int)d, v, 1, 0.0, y, 1);
}

// np.dot(a, b)（一维）
inline double np_ddot(const double* a, const double* b, int64_t d) {
    return cblas_ddot((int)d, a, 1, b, 1);
}

// 把行主 (rows, cols) 矩阵转置为行主 (cols, rows)（用于物化 .T 视图的行主逻辑序列化）
inline void np_transpose_copy(const double* src, int64_t rows, int64_t cols, double* dst) {
    for (int64_t i = 0; i < rows; i++)
        for (int64_t j = 0; j < cols; j++)
            dst[(size_t)j * rows + i] = src[(size_t)i * cols + j];
}
