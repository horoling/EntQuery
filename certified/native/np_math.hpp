// numpy 2.5.0 数学原语逐位复刻（bitwise-exact）。
// 来源：spike_l3.cpp（285/285 PASS），勿改动算法；出处见各函数注释。
// 供 cpp/replay 引擎使用；与 tests/spike_l3.cpp 中的副本保持同步（以本文件为准）。
#pragma once

#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

// ---- numpy pairwise summation（loops_utils.h.src 2.5.0 原样） ----
inline double np_pw_sum(const double* a, int64_t n) {
    if (n < 8) {
        double res = -0.0;  // numpy 以 -0.0 起始（保留 -0 序列的和）
        for (int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int j = 0; j < 8; j++) r[j] = a[j];
        int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int j = 0; j < 8; j++) r[j] += a[i + j];  // 顺序与 numpy 一致
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return np_pw_sum(a, n2) + np_pw_sum(a + n2, n - n2);
    }
}

// entropy_h 复刻：counts>0 过滤 → /tot → p*log2(p) → pairwise sum → 取负
inline double np_entropy_h(const int64_t* counts, int64_t k) {
    int64_t tot = 0;
    for (int64_t i = 0; i < k; i++) tot += counts[i];
    if (tot == 0) return 0.0;
    std::vector<double> x;
    x.reserve((size_t)k);
    for (int64_t i = 0; i < k; i++)
        if (counts[i] > 0) {
            double p = (double)counts[i] / (double)tot;
            x.push_back(p * std::log2(p));
        }
    return -np_pw_sum(x.data(), (int64_t)x.size());
}

// ---- numpy 2.5.0 aquicksort_（int64, reverse=false）原样复刻 ----
#define PYA_QS_STACK 128
#define SMALL_QUICKSORT 15

inline int npy_get_msb(int64_t n) { int r = 0; while (n >>= 1) r++; return r; }

inline void np_aheapsort(const int64_t* v, int64_t* tosort, int64_t n) {
    int64_t* a = tosort - 1;  // 1-based 堆
    int64_t i, j, l, tmp;
    for (l = n >> 1; l > 0; --l) {
        tmp = a[l];
        for (i = l, j = l << 1; j <= n;) {
            if (j < n && v[a[j]] < v[a[j + 1]]) j += 1;
            if (v[tmp] < v[a[j]]) { a[i] = a[j]; i = j; j += j; }
            else break;
        }
        a[i] = tmp;
    }
    for (; n > 1;) {
        tmp = a[n]; a[n] = a[1]; n -= 1;
        for (i = 1, j = 2; j <= n;) {
            if (j < n && v[a[j]] < v[a[j + 1]]) j++;
            if (v[tmp] < v[a[j]]) { a[i] = a[j]; i = j; j += j; }
            else break;
        }
        a[i] = tmp;
    }
}

// 对 v 升序非稳定快排，输出索引序 tosort（调用前须 iota）。
// numpy 语义：np.argsort(v)（int64，kind=quicksort 默认）。
inline void np_aquicksort(const int64_t* v, int64_t* tosort, int64_t num) {
    int64_t vp;
    int64_t* pl = tosort;
    int64_t* pr = tosort + num - 1;
    int64_t* stack[PYA_QS_STACK];
    int64_t** sptr = stack;
    int64_t *pm, *pi, *pj, *pk, vi;
    int depth[PYA_QS_STACK];
    int* psdepth = depth;
    int cdepth = npy_get_msb(num) * 2;

    for (;;) {
        if (cdepth < 0) {
            np_aheapsort(v, pl, pr - pl + 1);
            goto stack_pop;
        }
        while ((pr - pl) > SMALL_QUICKSORT) {
            pm = pl + ((pr - pl) >> 1);
            if (v[*pm] < v[*pl]) std::swap(*pm, *pl);
            if (v[*pr] < v[*pm]) std::swap(*pr, *pm);
            if (v[*pm] < v[*pl]) std::swap(*pm, *pl);
            vp = v[*pm];
            pi = pl;
            pj = pr - 1;
            std::swap(*pm, *pj);
            for (;;) {
                do { ++pi; } while (v[*pi] < vp);
                do { --pj; } while (vp < v[*pj]);
                if (pi >= pj) break;
                std::swap(*pi, *pj);
            }
            pk = pr - 1;
            std::swap(*pi, *pk);
            if (pi - pl < pr - pi) { *sptr++ = pi + 1; *sptr++ = pr; pr = pi - 1; }
            else { *sptr++ = pl; *sptr++ = pi - 1; pl = pi + 1; }
            *psdepth++ = --cdepth;
        }
        for (pi = pl + 1; pi <= pr; ++pi) {
            vi = *pi;
            vp = v[vi];
            pj = pi;
            pk = pi - 1;
            while (pj > pl && vp < v[*pk]) { *pj-- = *pk--; }
            *pj = vi;
        }
    stack_pop:
        if (sptr == stack) break;
        pr = *(--sptr);
        pl = *(--sptr);
        cdepth = *(--psdepth);
    }
}

// np.argsort(-counts)[:K]：对取负后的数组升序 aquicksort（非稳定，tie 由算法定）
inline std::vector<int64_t> np_argsort_neg(const int64_t* counts, int64_t k) {
    std::vector<int64_t> neg((size_t)k), perm((size_t)k);
    for (int64_t i = 0; i < k; i++) { neg[(size_t)i] = -counts[i]; perm[(size_t)i] = i; }
    if (k > 0) np_aquicksort(neg.data(), perm.data(), k);
    return perm;
}

// np.bincount(lab, minlength=k)：lab 值必须 < k
inline void np_bincount(const int32_t* lab, int64_t n, int64_t k, int64_t* counts) {
    std::memset(counts, 0, (size_t)k * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) {
        int64_t v = lab[i];
        counts[v]++;
    }
}

// np.argmax（一维）：SIMD 语义 = 显式取最低索引（首现）
inline int64_t np_argmax_d(const double* a, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (a[i] > a[best]) best = i;
    return best;
}

inline int64_t np_argmax_i64(const int64_t* a, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (a[i] > a[best]) best = i;
    return best;
}

// np.clip(x, 0.0, None) = minimum(maximum(x, 0), inf)；
// maximum: (a > b || isnan(a)) ? a : b → x>0 或 NaN 保原值，其余（含 -0.0）→ +0.0
inline double np_clip0(double x) {
    return (x > 0.0 || std::isnan(x)) ? x : 0.0;
}
