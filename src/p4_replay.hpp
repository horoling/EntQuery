// P4 几何重放引擎（p4_hybrid_geom.py 逐位移植，lam/control 臂族）。
// 逐位依据：CPP1–CPP4a 已锁定的 numpy/BLAS/RNG 语义层；本文件只做调度逻辑移植，
// 数值原语一律走 np_math.hpp / blas_np.hpp / rng_np.hpp，勿在此内联算术变体。
// 编译必须带 -ffp-contract=off。
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <mutex>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>

#include "rng_np.hpp"
#include "np_math.hpp"
#include "blas_np.hpp"

// 选题评分模式（实验臂扩展；默认 = 原 ID3 熵减语义，既有臂不受影响）
enum P4ScoreMode {
    P4_SM_ENTROPY = 0,         // 原语义：score0 = base_H - Σ w_s·h_s
    P4_SM_ERISK = 1,           // 期望 0-1 损失减：base_risk - Σ w_s·(1-max_share_s)
    P4_SM_ENTROPY_SMOOTH = 2,  // Dirichlet(α) 平滑熵（伪计数）
};

struct P4Params {
    double sprt_delta = 1e-3;    // P4_SPRT_DELTA（P1 定稿 1e-3；delta2 实验 0.01）
    int64_t rmax = 25;           // RMAX
    int64_t qmax = 120;
    int64_t K = 32;              // choose_cut_control_rng K
    int64_t sub = 20000;         // choose_cut_control_rng sub
    double floor_frac = 0.10;    // run_replay floor_frac
    double target_frac = 0.5;    // run_replay target_frac
    int64_t hr_steps = 15;       // run_replay hr_steps
    // ---- 实验臂扩展（默认值 = 原语义） ----
    P4ScoreMode score_mode = P4_SM_ENTROPY;
    double dsm_alpha = 1.0;      // 平滑伪计数 α（SM_ENTROPY_SMOOTH 用）
    bool adapt_thr = false;      // mm→thr 自适应票档（Python adapt 臂：大刀重票/碎刀单票）
    double adapt_t1 = 0.30;      // P4_ADAPT_T1：mm>T1 → thr=3
    double adapt_t2 = 0.10;      // P4_ADAPT_T2：T2<mm≤T1 → thr=2；mm≤T2 → 单票
    bool mech = false;           // mech 臂：路径闭包门控起步（hs1：dcnt0=±1 起步的 SPRT）
    const unsigned char* adjmat = nullptr;  // 邻接过滤（k×k，--adj 预计算；null=不过滤）。
                                             // 依据：共享 facet 是 conv(C) 全局几何性质，
                                             // 非相邻对在任意凸可行域内保持非相邻（静态可筛）。
};

struct P4Result {
    int64_t questions, votes, correct, n_wrong, n_resample;
};

// ---- 调试探针（对拍 scripts/cpp_port/probe_replay_debug.py，定稿后可整体移除）----
// 驱动在调用 p4_run_replay 前置 P4_DBG_ON=目标 trial（>=0 才打印），其余时刻复位 -1。
extern int64_t P4_DBG_ON;
inline bool p4_dbg_on() { return P4_DBG_ON >= 0; }
inline std::string p4_whex(const double* w, int64_t d) {
    static const char* HD = "0123456789abcdef";
    std::string s;
    for (int64_t i = 0; i < d; i++) {
        unsigned char b[8];
        memcpy(b, &w[i], 8);
        for (int j = 0; j < 8; j++) {
            s.push_back(HD[b[j] >> 4]);
            s.push_back(HD[b[j] & 15]);
        }
    }
    return s;
}

// ---------------- 性能剖面（各阶段累计秒；P4_PROFILE=1 时 test_replay 退出前打印） ----------------
// trial 间并行时多线程同时累计，走 mutex（调用点每 trial 仅数十次，争用可忽略）。
struct P4Prof { double init = 0, choose = 0, gemv = 0, hr = 0, relabel = 0, feas = 0, uniq = 0,
                interact = 0 /* 每问交互段包络（choose→应答→过滤→补给，与子段重叠） */; };
extern P4Prof P4_PROF;
extern std::mutex P4_PROF_MTX;
inline void p4_prof_add(double P4Prof::*fld, double dt) {
    std::lock_guard<std::mutex> lk(P4_PROF_MTX);
    P4_PROF.*fld += dt;
}
inline double p4_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------- init_particles（p4_hybrid_geom.py init_particles, batch=8192） ----------------
// g = rng.exponential(1,(b,d)); g /= g.sum(1,keepdims=True);
// lab = argmax(g @ C.T.astype(f64), axis=1)
inline void p4_init_particles(const float* C, int64_t k, int64_t d, int64_t N,
                              GeneratorNp& rng, std::vector<double>& P,
                              std::vector<int32_t>& lab) {
    double t0_ = p4_now();
    P.assign((size_t)N * d, 0.0);
    lab.assign((size_t)N, 0);
    // Ct = C.T.astype(np.float64)：逻辑 (d,k) 行主序列化 Ct[i*k+j] = C[j][i]
    std::vector<double> Ct((size_t)d * k);
    for (int64_t j = 0; j < k; j++)
        for (int64_t i = 0; i < d; i++)
            Ct[(size_t)i * k + j] = (double)C[(size_t)j * d + i];
    const int64_t batch = 8192;
    // 分块融合 argmax：(batch,k) 大输出不物化，块常驻缓存即时折叠
    std::vector<int64_t> argb((size_t)batch);
    std::vector<double> mxb((size_t)batch);
    for (int64_t done = 0; done < N; ) {
        int64_t b = std::min(batch, N - done);
        std::vector<double> g = rng.exponential(1.0, (size_t)(b * d));
        for (int64_t i = 0; i < b; i++) {
            double s = np_pw_sum(&g[(size_t)i * d], d);
            for (int64_t j = 0; j < d; j++) g[(size_t)i * d + j] /= s;
        }
        memcpy(&P[(size_t)done * d], g.data(), (size_t)b * d * sizeof(double));
        np_gemm_argmax_col(g.data(), Ct.data(), b, d, k, argb.data(), mxb.data());
        for (int64_t i = 0; i < b; i++)
            lab[(size_t)(done + i)] = (int32_t)argb[(size_t)i];
        done += b;
    }
    p4_prof_add(&P4Prof::init, p4_now() - t0_);
}

// ---------------- relabel（p4_hybrid_geom.py relabel, batch=8192） ----------------
inline void p4_relabel(const double* P, int64_t nP, const float* C, int64_t k, int64_t d,
                       std::vector<int32_t>& lab) {
    double t0_ = p4_now();
    lab.assign((size_t)nP, 0);
    std::vector<double> Ct((size_t)d * k);
    for (int64_t j = 0; j < k; j++)
        for (int64_t i = 0; i < d; i++)
            Ct[(size_t)i * k + j] = (double)C[(size_t)j * d + i];
    const int64_t batch = 8192;
    // 分块融合 argmax：(batch,k) 大输出不物化，块常驻缓存即时折叠
    std::vector<int64_t> argb((size_t)batch);
    std::vector<double> mxb((size_t)batch);
    for (int64_t s = 0; s < nP; s += batch) {
        int64_t b = std::min(batch, nP - s);
        np_gemm_argmax_col(&P[(size_t)s * d], Ct.data(), b, d, k, argb.data(), mxb.data());
        for (int64_t i = 0; i < b; i++)
            lab[(size_t)(s + i)] = (int32_t)argb[(size_t)i];
    }
    p4_prof_add(&P4Prof::relabel, p4_now() - t0_);
}

// ---------------- constraints_feasible（tol=1e-9） ----------------
// ((P @ W.T - b[None,:]) * side[None,:]) >= -tol 的 all(1)
inline void p4_constraints_feasible(const double* P, int64_t nP, const double* W, int64_t m,
                                    int64_t d, const double* b, const double* side,
                                    std::vector<char>& mask) {
    double t0_ = p4_now();
    if (m == 0) { mask.assign((size_t)nP, 1); p4_prof_add(&P4Prof::feas, p4_now() - t0_); return; }
    std::vector<double> WT((size_t)d * m);
    np_transpose_copy(W, m, d, WT.data());
    std::vector<double> Srow((size_t)nP * m), Scol((size_t)nP * m);
    np_gemm_bF(P, WT.data(), nP, d, m, Srow.data(), Scol.data());
    mask.assign((size_t)nP, 1);
    for (int64_t i = 0; i < nP; i++) {
        for (int64_t j = 0; j < m; j++) {
            if (!(((Srow[(size_t)i * m + j] - b[j]) * side[j]) >= -1e-9)) {
                mask[(size_t)i] = 0;
                break;
            }
        }
    }
    p4_prof_add(&P4Prof::feas, p4_now() - t0_);
}

// ---------------- hit_and_run（p4_hybrid_geom.py hit_and_run, steps 次） ----------------
// 每步：V=standard_normal(n,d)；V -= mean(1)；A=[ (P@W.T-b)*side , P ]；
// B=[ (V@W.T)*side , V ]；t_hi/t_lo 逐行 ±inf 截断；t=t_lo+rand*(t_hi-t_lo)，bad→0；
// P += t*V。收尾：clip(P,0,None)→行和归一。
inline std::vector<double> p4_hit_and_run(const std::vector<double>& P0, int64_t nP,
                                          const double* W, int64_t m, int64_t d,
                                          const double* b, const double* side,
                                          int64_t steps, GeneratorNp& rng) {
    double t0_ = p4_now();
    std::vector<double> P = P0;
    std::vector<double> WT((size_t)d * m);
    np_transpose_copy(W, m, d, WT.data());
    std::vector<double> ScolP((size_t)nP * m), ScolV((size_t)nP * m);
    std::vector<double> t_hi((size_t)nP), t_lo((size_t)nP), t((size_t)nP);

    for (int64_t st = 0; st < steps; st++) {
        std::vector<double> V = rng.standard_normal((size_t)(nP * d));
        for (int64_t i = 0; i < nP; i++) {
            double mean = np_pw_sum(&V[(size_t)i * d], d) / (double)d;
            for (int64_t j = 0; j < d; j++) V[(size_t)i * d + j] -= mean;
        }
        // 直接从列主 GEMM 输出折叠 t_hi/t_lo，免行主转置与 A/B 拼接物化
        np_gemm_col(P.data(), WT.data(), nP, d, m, ScolP.data());
        np_gemm_col(V.data(), WT.data(), nP, d, m, ScolV.data());
        // t_hi = where(neg, -A/B, inf).min(1)；t_lo = where(pos, -A/B, -inf).max(1)
        // 折叠序 j=0..md-1 不变：约束列 j<m 从列主读，P/V 列 j≥m 直读。
        // 非候选值 ±inf：min/max(acc,±inf)=acc（acc 恒有限，|B|>1e-12 保证 v 有限），
        // 跳过等价；初值 ±inf 与"首元素初始化 acc"逐位一致（acc==v 时两边都取 v）。
        for (int64_t i = 0; i < nP; i++) {
            t_hi[(size_t)i] = INFINITY;
            t_lo[(size_t)i] = -INFINITY;
        }
        for (int64_t j = 0; j < m; j++) {
            const double* Sp = ScolP.data() + (size_t)j * nP;
            const double* Sv = ScolV.data() + (size_t)j * nP;
            double bj = b[j], sj = side[j];
            for (int64_t i = 0; i < nP; i++) {
                double A = (Sp[i] - bj) * sj;
                double B = Sv[i] * sj;
                if (B < -1e-12) {
                    double v = -A / B;
                    if (!(t_hi[(size_t)i] < v)) t_hi[(size_t)i] = v;
                }
                if (B > 1e-12) {
                    double v = -A / B;
                    if (!(t_lo[(size_t)i] > v)) t_lo[(size_t)i] = v;
                }
            }
        }
        for (int64_t jj = 0; jj < d; jj++) {
            for (int64_t i = 0; i < nP; i++) {
                double A = P[(size_t)i * d + jj];
                double B = V[(size_t)i * d + jj];
                if (B < -1e-12) {
                    double v = -A / B;
                    if (!(t_hi[(size_t)i] < v)) t_hi[(size_t)i] = v;
                }
                if (B > 1e-12) {
                    double v = -A / B;
                    if (!(t_lo[(size_t)i] > v)) t_lo[(size_t)i] = v;
                }
            }
        }
        // t = t_lo + rng.random(n) * (t_hi - t_lo)；bad = t_hi < t_lo → t=0
        std::vector<double> r = rng.random((size_t)nP);
        for (int64_t i = 0; i < nP; i++)
            t[(size_t)i] = t_lo[(size_t)i] + r[(size_t)i] * (t_hi[(size_t)i] - t_lo[(size_t)i]);
        for (int64_t i = 0; i < nP; i++)
            if (t_hi[(size_t)i] < t_lo[(size_t)i]) t[(size_t)i] = 0.0;
        // P += t[:,None] * V
        for (int64_t i = 0; i < nP; i++) {
            double ti = t[(size_t)i];
            if (ti == 0.0) continue;  // t*V 全 ±0，加法不改变 P 值（±0 语义见下注）
            for (int64_t j = 0; j < d; j++)
                P[(size_t)i * d + j] += ti * V[(size_t)i * d + j];
        }
    }
    // 注：ti==0 时 numpy 也执行 0*V+P——0*V 的结果为 ±0，x + ±0 == x（x 非 ±0 时），
    // x=±0 时 +0 与 -0 的差异已在后续 clip 归一为 +0，不影响任何比较/输出。故跳过安全。
    // np.clip(P, 0.0, None, out=P)
    for (size_t i = 0; i < P.size(); i++) P[i] = np_clip0(P[i]);
    // P /= P.sum(1, keepdims=True)
    for (int64_t i = 0; i < nP; i++) {
        double s = np_pw_sum(&P[(size_t)i * d], d);
        for (int64_t j = 0; j < d; j++) P[(size_t)i * d + j] /= s;
    }
    p4_prof_add(&P4Prof::hr, p4_now() - t0_);
    return P;
}

// Dirichlet(α) 平滑熵（实验臂专用语义，非 numpy 复刻）：
// p_i = (counts_i + α) / (tot + nbins·α)，对全部 nbins 求熵（零计数箱获得 α 伪计数质量）
inline double p4_entropy_h_smooth(const int64_t* counts, int64_t nbins, double alpha) {
    double tot = (double)nbins * alpha;
    for (int64_t i = 0; i < nbins; i++) tot += (double)counts[i];
    if (tot <= 0.0) return 0.0;
    double denom = 1.0 / tot;
    double h = 0.0;
    for (int64_t i = 0; i < nbins; i++) {
        double p = ((double)counts[i] + alpha) * denom;
        h -= p * std::log2(p);
    }
    return h;
}

// ---------------- choose_cut_control_rng（对照臂族：control/lam05/lam1/lam2/...） ----------------
struct P4Cut {
    bool ok = false;             // false ≡ Python 返回 None
    std::vector<double> w;
    double b = 0.0;
    int64_t pa = -1, pb = -1;    // w = C[pa]-C[pb] 的点对下标（eye 兜底/None 时 -1；mech 臂用）
};

inline P4Cut p4_choose_cut_control_rng(const std::vector<double>& P, int64_t nP,
                                       const std::vector<int32_t>& lab,
                                       const float* C, int64_t k, int64_t d,
                                       GeneratorNp& rng,
                                       int64_t K, int64_t sub, int64_t min_kills, double lam,
                                       std::vector<int64_t>& counts_scratch,
                                       P4ScoreMode sm = P4_SM_ENTROPY,
                                       double dsm_alpha = 1.0,
                                       const unsigned char* adjmat = nullptr) {
    P4Cut out;
    counts_scratch.assign((size_t)k, 0);
    // counts = np.bincount(lab, minlength=k)
    np_bincount(lab.data(), nP, k, counts_scratch.data());
    // top = np.argsort(-counts)[:K]; top = top[counts[top] > 0]
    // numpy 语义：先切前 K 名（不论零计数），再过滤零计数
    std::vector<int64_t> perm = np_argsort_neg(counts_scratch.data(), k);
    std::vector<int64_t> top;
    for (int64_t i = 0; i < k && i < K; i++) top.push_back(perm[(size_t)i]);
    {
        std::vector<int64_t> top2;
        for (int64_t t : top)
            if (counts_scratch[(size_t)t] > 0) top2.push_back(t);
        top = std::move(top2);
    }
    if ((int64_t)top.size() < 2) {
        if (p4_dbg_on())
            fprintf(stderr, "CUT src eye L %lld\n", (long long)top.size());
        out.ok = true;                       // np.eye(d)[0], 0.0（调用前已判 eff>1，不会发生）
        out.w.assign((size_t)d, 0.0);
        out.w[0] = 1.0;
        out.b = 0.0;
        return out;
    }
    int64_t n = nP;
    int64_t ss = std::min(sub, n);
    std::vector<int64_t> idx = rng.choice_no_replace(n, ss);
    std::vector<double> Ps((size_t)ss * d);
    std::vector<int32_t> ls((size_t)ss);
    for (int64_t i = 0; i < ss; i++) {
        memcpy(&Ps[(size_t)i * d], &P[(size_t)idx[(size_t)i] * d], (size_t)d * sizeof(double));
        ls[(size_t)i] = lab[(size_t)idx[(size_t)i]];
    }
    // 子样本标签压缩映射：unique 升序 → compact id。bincount/熵扫描从 k 降到 uc，
    // 且 compact 升序 = 标签升序 → np_entropy_h 非零收集序不变（逐位一致）。
    std::vector<int32_t> lsorted(ls);
    std::sort(lsorted.begin(), lsorted.end());
    lsorted.erase(std::unique(lsorted.begin(), lsorted.end()), lsorted.end());
    const int64_t uc = (int64_t)lsorted.size();
    std::vector<int32_t> lut((size_t)k, -1);
    for (int64_t i = 0; i < uc; i++) lut[lsorted[(size_t)i]] = (int32_t)i;
    std::vector<int32_t> ls_c((size_t)ss);
    for (int64_t i = 0; i < ss; i++) ls_c[(size_t)i] = lut[ls[(size_t)i]];
    // base_H = entropy_h(np.bincount(ls, minlength=k))；实验臂按 sm 换准则
    np_bincount(ls.data(), ss, k, counts_scratch.data());
    double base_H = 0.0, base_risk = 0.0;
    if (sm == P4_SM_ERISK) {
        int64_t mx = 0;
        for (int64_t i = 0; i < k; i++)
            if (counts_scratch[(size_t)i] > mx) mx = counts_scratch[(size_t)i];
        base_risk = 1.0 - (double)mx / (double)ss;
    } else if (sm == P4_SM_ENTROPY_SMOOTH) {
        base_H = p4_entropy_h_smooth(counts_scratch.data(), k, dsm_alpha);
    } else {
        base_H = np_entropy_h(counts_scratch.data(), k);
    }
    // Cf64 = C.astype(np.float64)（C 连续保持）
    std::vector<double> Cf((size_t)k * d);
    for (int64_t i = 0; i < k * d; i++) Cf[(size_t)i] = (double)C[(size_t)i];

    // pairs = [(a,b) for i,a in enumerate(top) for b in top[i+1:]]
    int64_t L = (int64_t)top.size();
    std::vector<std::pair<int64_t,int64_t>> pairs;
    if (adjmat) {
        // 邻接过滤：只枚举 conv(C) 内 facet 相邻的对（非相邻对切平面必穿过第三候选区域
        // 内部=脏切，且该性质静态、不随可行域收缩改变）。top-K 内无相邻对时退回全对，
        // 防止提前终止改变结束口径。
        for (int64_t i = 0; i < L; i++)
            for (int64_t j = i + 1; j < L; j++)
                if (adjmat[(size_t)top[(size_t)i] * (size_t)k + (size_t)top[(size_t)j]])
                    pairs.push_back({top[(size_t)i], top[(size_t)j]});
    }
    if (pairs.empty()) {
        pairs.reserve((size_t)(L * (L - 1) / 2));
        for (int64_t i = 0; i < L; i++)
            for (int64_t j = i + 1; j < L; j++)
                pairs.push_back({top[(size_t)i], top[(size_t)j]});
    }

    const int64_t CH = 64;
    double best_score = -1.0, fb_score = -1.0;
    bool has_best = false, has_fb = false;
    int64_t best_pa = -1, best_pb = -1, fb_pa = -1, fb_pb = -1;
    std::vector<double> best_w, fb_w;
    std::vector<double> Wp, WT, Scol;
    Scol.resize((size_t)ss * 64);   // 列主 (ss, ch≤64)，一次预分配，GEMM 覆盖写
    std::vector<int64_t> cnt_p((size_t)uc), cnt_m((size_t)uc);

    for (int64_t s0 = 0; s0 < (int64_t)pairs.size(); s0 += CH) {
        int64_t e0 = std::min(s0 + CH, (int64_t)pairs.size());
        int64_t ch = e0 - s0;
        Wp.assign((size_t)ch * d, 0.0);
        for (int64_t c = 0; c < ch; c++) {
            int64_t a = pairs[(size_t)(s0 + c)].first, bb = pairs[(size_t)(s0 + c)].second;
            for (int64_t j = 0; j < d; j++)
                Wp[(size_t)c * d + j] = Cf[(size_t)a * d + j] - Cf[(size_t)bb * d + j];
        }
        // S = Ps @ Wp.T：(ss, ch)，列主存储（逐 pair 按"列"扫描 = 连续访问）
        WT.assign((size_t)d * ch, 0.0);
        np_transpose_copy(Wp.data(), ch, d, WT.data());
        np_gemm_col(Ps.data(), WT.data(), ss, d, ch, Scol.data());
        for (int64_t c = 0; c < ch; c++) {
            const double* Sc = Scol.data() + (size_t)c * ss;
            const int64_t a = pairs[(size_t)(s0 + c)].first, bb = pairs[(size_t)(s0 + c)].second;
            // 单遍扫描：n_p 计数 + plus/minus 双侧 compact bincount（计数与顺序无关）
            std::memset(cnt_p.data(), 0, (size_t)uc * sizeof(int64_t));
            std::memset(cnt_m.data(), 0, (size_t)uc * sizeof(int64_t));
            int64_t n_p = 0;
            for (int64_t i = 0; i < ss; i++) {
                if (Sc[i] >= 0) { n_p++; cnt_p[(size_t)ls_c[(size_t)i]]++; }
                else            cnt_m[(size_t)ls_c[(size_t)i]]++;
            }
            int64_t n_m = ss - n_p;
            if (n_p == 0 || n_m == 0) continue;
            // h_p / h_m：compact 熵（非零收集序 = 标签升序 = numpy 序，逐位一致）
            int64_t u_p = 0, u_m = 0;
            for (int64_t i = 0; i < uc; i++) {
                if (cnt_p[(size_t)i]) u_p++;
                if (cnt_m[(size_t)i]) u_m++;
            }
            double score0;
            if (sm == P4_SM_ERISK) {
                // 期望 0-1 损失减：两侧各自取 Bayes 最优标签（最大计数），余风险 = 1 - max_share
                int64_t mxp = 0, mxm = 0;
                for (int64_t i = 0; i < uc; i++) {
                    if (cnt_p[(size_t)i] > mxp) mxp = cnt_p[(size_t)i];
                    if (cnt_m[(size_t)i] > mxm) mxm = cnt_m[(size_t)i];
                }
                double risk_p = 1.0 - (double)mxp / (double)n_p;
                double risk_m = 1.0 - (double)mxm / (double)n_m;
                score0 = base_risk - ((double)n_p / (double)ss) * risk_p
                         - ((double)n_m / (double)ss) * risk_m;
            } else {
                double h_p, h_m;
                if (sm == P4_SM_ENTROPY_SMOOTH) {
                    h_p = p4_entropy_h_smooth(cnt_p.data(), uc, dsm_alpha);
                    h_m = p4_entropy_h_smooth(cnt_m.data(), uc, dsm_alpha);
                } else {
                    h_p = np_entropy_h(cnt_p.data(), uc);
                    h_m = np_entropy_h(cnt_m.data(), uc);
                }
                score0 = base_H - ((double)n_p / (double)ss) * h_p
                         - ((double)n_m / (double)ss) * h_m;
            }
            if (score0 > fb_score) {  // 兜底 = 无过滤纯 ΔH 最优
                fb_score = score0;
                fb_w.assign(Wp.begin() + (size_t)c * d, Wp.begin() + (size_t)(c + 1) * d);
                fb_pa = a; fb_pb = bb;
                has_fb = true;
            }
            double kills = 0.0;
            if (min_kills > 0 || lam > 0) {
                // kills = (n_p*(kk-u_p) + n_m*(kk-u_m)) / len(ls)（整数分子，浮点除）
                int64_t kk = k;
                int64_t num = n_p * (kk - u_p) + n_m * (kk - u_m);
                kills = (double)num / (double)ss;
                if (min_kills > 0 && kills < (double)min_kills) continue;
            }
            double score = score0 + lam * kills;
            if (score > best_score) {
                best_score = score;
                best_w.assign(Wp.begin() + (size_t)c * d, Wp.begin() + (size_t)(c + 1) * d);
                best_pa = a; best_pb = bb;
                has_best = true;
            }
        }
    }
    if (p4_dbg_on()) {
        const char* src = has_best ? "best" : (has_fb ? "fb" : "none");
        const double* wsel = has_best ? best_w.data() : (has_fb ? fb_w.data() : nullptr);
        fprintf(stderr, "CUT src %s L %lld top0 %lld top1 %lld BH %a best %a fb %a w %s\n",
                src, (long long)L,
                (long long)(L > 0 ? top[0] : -1), (long long)(L > 1 ? top[1] : -1),
                base_H, best_score, fb_score,
                wsel ? p4_whex(wsel, d).c_str() : "-");
    }
    if (has_best) { out.ok = true; out.w = std::move(best_w); out.b = 0.0; out.pa = best_pa; out.pb = best_pb; }
    else if (has_fb) { out.ok = true; out.w = std::move(fb_w); out.b = 0.0; out.pa = fb_pa; out.pb = fb_pb; }
    return out;
}

// ---------------- sprt_votes（p4_hybrid_geom.py sprt_votes, RMAX 截断） ----------------
inline std::pair<bool,int64_t> p4_sprt_votes_thr(bool true_plus, double theta, GeneratorNp& rng,
                                                 int64_t thr, int64_t rmax) {
    int64_t dcnt = 0, v = 0;
    for (;;) {
        v += 1;
        dcnt += (rng.random() < 1.0 - theta) ? 1 : -1;
        int64_t ad = dcnt >= 0 ? dcnt : -dcnt;
        if (ad >= thr || v >= rmax) break;
    }
    bool applied = (dcnt > 0) ? true_plus : !true_plus;
    return {applied, v};
}

inline std::pair<bool,int64_t> p4_sprt_votes(bool true_plus, double theta, GeneratorNp& rng,
                                             double delta, int64_t rmax) {
    int64_t thr = (int64_t)std::ceil(std::log((1.0 - delta) / delta)
                                     / std::log((1.0 - theta) / theta));
    return p4_sprt_votes_thr(true_plus, theta, rng, thr, rmax);
}

// mech 臂专用：带符号 dcnt0 起步的 SPRT（hs1：路径闭包见证链 → 链向 ±1 起步）。
// |dcnt0| < thr 保证 ≥1 张交互票；dcnt0=0 时游走/平局/RMAX 语义与 p4_sprt_votes_thr 逐位一致
//（独立实现，原函数不改动）。
inline std::pair<bool,int64_t> p4_sprt_votes_thr_d0(bool true_plus, double theta, GeneratorNp& rng,
                                                    int64_t thr, int64_t rmax, int64_t dcnt0) {
    int64_t dcnt = dcnt0, v = 0;
    for (;;) {
        v += 1;
        dcnt += (rng.random() < 1.0 - theta) ? 1 : -1;
        int64_t ad = dcnt >= 0 ? dcnt : -dcnt;
        if (ad >= thr || v >= rmax) break;
    }
    bool applied = (dcnt > 0) ? true_plus : !true_plus;
    return {applied, v};
}

// ---------------- run_replay（p4_hybrid_geom.py run_replay，lam/control 臂） ----------------
// 外生刀序列（配对实验用）：ext->record=false 时选刀不从 RNG 抽（不消耗随机数），按 ext 给定的
// (pa,pb) 逐问取刀，w=C[pa]-C[pb] 重算（与 choose_cut 内 Cf 差逐位同式）；序列用尽即按
// cut=None 口径结束。ext->record=true 为导出模式：正常选刀并逐问 push 到 ext。
struct P4ExtCuts {
    std::vector<int64_t> pa, pb;
    std::vector<char> applied;   // 重放模式：固定裁决（=导出运行的 applied），轨迹与导出运行逐问一致
    bool record = false;         // true=导出模式（正常选刀+逐问 push）；false=重放模式（按 pa/pb 取刀）
};
inline P4Result p4_run_replay(const float* C, int64_t k, int64_t d,
                              const std::vector<double>& u_star,
                              double lam, double theta,
                              const std::vector<double>& P0, const std::vector<int32_t>& lab0,
                              GeneratorNp& rng, const P4Params& pm,
                              P4ExtCuts* ext = nullptr) {
    std::vector<double> P = P0;
    std::vector<int32_t> lab = lab0;
    int64_t nP = (int64_t)lab0.size();
    int64_t nP0 = nP;
    std::vector<double> Wl;            // (m, d) 行主追加
    std::vector<double> bl, sl;
    int64_t m = 0;

    // c_star = argmax(C.astype(f64) @ u_star)
    std::vector<double> Cf((size_t)k * d);
    for (int64_t i = 0; i < k * d; i++) Cf[(size_t)i] = (double)C[(size_t)i];
    std::vector<double> cs((size_t)k);
    np_gemv(Cf.data(), u_star.data(), k, d, cs.data());
    int64_t c_star = np_argmax_d(cs.data(), k);
    if (p4_dbg_on()) fprintf(stderr, "CSTAR %lld\n", (long long)c_star);

    bool guard = true;
    int64_t Q = 0, votes = 0, n_wrong = 0, n_res = 0;
    int64_t final_lab = -1;
    bool has_final = false;

    // mech 臂：已蕴含点对有向边的传递闭包。reach[i][j]=1 ⇔ 已有 i≻j 的见证链
    //（i≻j 断言在真实 u 下成立的方向；对角恒 0，环上双向时门控自然关闭）。
    std::vector<std::vector<char>> reach;
    if (pm.mech) reach.assign((size_t)k, std::vector<char>((size_t)k, 0));

    // 复用缓冲
    std::vector<int64_t> counts((size_t)k, 0);
    std::vector<double> Pw, Wu;
    std::vector<char> mask, okmask;
    std::vector<int32_t> sorted_lab;

    while (Q < pm.qmax) {
        // labels_alive = np.unique(lab)；eff = set(unique) | {c_star if guard}
        // 注意：lab 压缩后不 resize（容量含陈旧尾段），只排序/统计前 nP 个
        double tu_ = p4_now();
        sorted_lab.assign(lab.begin(), lab.begin() + nP);
        std::sort(sorted_lab.begin(), sorted_lab.end());
        int64_t u_count = 0;
        bool has_cstar = false;
        for (int64_t i = 0; i < nP; i++) {
            if (i == 0 || sorted_lab[(size_t)i] != sorted_lab[(size_t)i - 1]) {
                u_count++;
                if ((int64_t)sorted_lab[(size_t)i] == c_star) has_cstar = true;
            }
        }
        int64_t eff = u_count + ((guard && !has_cstar) ? 1 : 0);
        p4_prof_add(&P4Prof::uniq, p4_now() - tu_);
        if (p4_dbg_on()) {
            fprintf(stderr, "Q %lld nP %lld alive %lld guard %d\n", (long long)Q,
                    (long long)nP, (long long)u_count, guard ? 1 : 0);
            np_bincount(lab.data(), nP, k, counts.data());
            std::string bs;
            for (int64_t i = 0; i < k; i++) {
                if (!counts[(size_t)i]) continue;
                char bbuf[48];
                snprintf(bbuf, sizeof bbuf, "%s%lld:%lld", bs.empty() ? "" : " ",
                         (long long)i, (long long)counts[(size_t)i]);
                bs += bbuf;
            }
            fprintf(stderr, "ALIVEB %s\n", bs.c_str());
        }
        if (eff <= 1) {
            if (guard) final_lab = c_star;
            else final_lab = u_count > 0 ? (int64_t)sorted_lab[0] : c_star;
            has_final = true;
            break;
        }
        // ---- 选刀（lam2 走 choose_cut_control_rng(lam=2.0)）----
        double tq_ = p4_now();   // 每问交互段包络（RI harness start/stop_timer 口径）
        double tc_ = p4_now();
        P4Cut cut;
        if (ext && !ext->record) {   // 重放模式：按外生序列取刀，不消耗 RNG
            if (Q >= (int64_t)ext->pa.size()) {
                p4_prof_add(&P4Prof::interact, p4_now() - tq_);
                break;            // 序列用尽 → cut=None 同口径结束
            }
            cut.ok = true;
            cut.pa = ext->pa[(size_t)Q]; cut.pb = ext->pb[(size_t)Q];
            if (cut.pa < 0 || cut.pb < 0) {   // eye 兜底刀不会入 log；防御性终止
                p4_prof_add(&P4Prof::interact, p4_now() - tq_);
                break;
            }
            cut.w.assign((size_t)d, 0.0);
            for (int64_t j = 0; j < d; j++)
                cut.w[(size_t)j] = (double)C[(size_t)cut.pa * d + j]
                                 - (double)C[(size_t)cut.pb * d + j];
            cut.b = 0.0;
        }
        if (!ext || ext->record) {
            cut = p4_choose_cut_control_rng(P, nP, lab, C, k, d, rng,
                                            pm.K, pm.sub, /*min_kills=*/0, lam, counts,
                                            pm.score_mode, pm.dsm_alpha, pm.adjmat);
        }
        p4_prof_add(&P4Prof::choose, p4_now() - tc_);
        if (!cut.ok) { p4_prof_add(&P4Prof::interact, p4_now() - tq_); break; }  // cut is None → 以 qmax 兜底口径结束
        if (ext && ext->record) { ext->pa.push_back(cut.pa); ext->pb.push_back(cut.pb); }  // 只记录真刀
        // ---- 应答 ----
        double wd = np_ddot(cut.w.data(), u_star.data(), d);
        bool true_plus = wd >= cut.b;
        // P@w 提前算（adapt 臂 mm 需要；其余臂复用于过滤——确定性计算，无 RNG 交互，
        // 数值与原"应答后计算"逐位一致，仅 gemv 计时桶前移）
        double tg_ = p4_now();
        Pw.assign((size_t)nP, 0.0);
        np_gemv(P.data(), cut.w.data(), nP, d, Pw.data());
        p4_prof_add(&P4Prof::gemv, p4_now() - tg_);
        bool applied;
        int64_t v;
        if (theta == 0) {
            applied = true_plus; v = 1;
        } else if (pm.adapt_thr) {
            // 自适应票档（Python adapt 臂语义）：mm = 少数侧粒子质量占比，
            // 对半大刀（mm 大）一错删近半粒子致命 → 重票；碎刀删除质量小 → 单票
            int64_t n_plus = 0;
            for (int64_t i = 0; i < nP; i++)
                if (Pw[(size_t)i] >= cut.b) n_plus++;
            double mm = (double)std::min<int64_t>(n_plus, nP - n_plus) / (double)nP;
            int64_t thr_eff = mm > pm.adapt_t1 ? 3 : (mm > pm.adapt_t2 ? 2 : 1);
            auto rv = p4_sprt_votes_thr(true_plus, theta, rng, thr_eff, pm.rmax);
            applied = rv.first; v = rv.second;
            if (p4_dbg_on())
                fprintf(stderr, "SPRT tp %d ap %d v %lld mm %.3f thr %lld\n",
                        true_plus ? 1 : 0, applied ? 1 : 0, (long long)v, mm, (long long)thr_eff);
        } else if (pm.mech) {
            // mech 门控：当前刀恰为点对 cut (pa,pb) 且闭包已有单侧见证链 → 链向 ±1 起步（hs1）；
            // clip |dcnt0| ≤ thr-1 保 ≥1 张交互票；无链/双向（环）→ dcnt0=0 全价 SPRT。
            int64_t thr = (int64_t)std::ceil(std::log((1.0 - pm.sprt_delta) / pm.sprt_delta)
                                             / std::log((1.0 - theta) / theta));
            int64_t dcnt0 = 0;
            if (cut.pa >= 0 && cut.pa != cut.pb) {
                bool fw = reach[(size_t)cut.pa][(size_t)cut.pb] != 0;   // 链 pa≻pb → 支持 true_plus
                bool bw = reach[(size_t)cut.pb][(size_t)cut.pa] != 0;
                if (fw != bw) {
                    dcnt0 = fw ? 1 : -1;
                    if (thr > 1 && dcnt0 > thr - 1) dcnt0 = thr - 1;
                    if (thr > 1 && dcnt0 < -(thr - 1)) dcnt0 = -(thr - 1);
                }
            }
            auto rv = p4_sprt_votes_thr_d0(true_plus, theta, rng, thr, pm.rmax, dcnt0);
            applied = rv.first; v = rv.second;
            if (p4_dbg_on())
                fprintf(stderr, "SPRT tp %d ap %d v %lld dcnt0 %lld\n",
                        true_plus ? 1 : 0, applied ? 1 : 0, (long long)v, (long long)dcnt0);
        } else {
            auto rv = p4_sprt_votes(true_plus, theta, rng, pm.sprt_delta, pm.rmax);
            applied = rv.first; v = rv.second;
            if (p4_dbg_on())
                fprintf(stderr, "SPRT tp %d ap %d v %lld\n",
                        true_plus ? 1 : 0, applied ? 1 : 0, (long long)v);
        }
        votes += v; Q += 1;
        if (ext && !ext->record) applied = ext->applied[(size_t)Q - 1] != 0;  // 固定裁决：轨迹与导出运行一致
        if (ext && ext->record) ext->applied.push_back(applied ? 1 : 0);
        if (applied != true_plus) n_wrong++;
        // mech：applied 确立一条方向边（applied=true ⇔ pa≻pb），增量更新传递闭包 O(k²)
        if (pm.mech && cut.pa >= 0) {
            int64_t eu = applied ? cut.pa : cut.pb;
            int64_t ev = applied ? cut.pb : cut.pa;
            if (eu != ev && !reach[(size_t)eu][(size_t)ev]) {
                for (int64_t i = 0; i < k; i++) {
                    if (!(i == eu || reach[(size_t)i][(size_t)eu])) continue;  // i ⇒ eu
                    const char* rvv = reach[(size_t)ev].data();
                    char* ri = reach[(size_t)i].data();
                    for (int64_t j = 0; j < k; j++)
                        if (j == ev || rvv[j]) ri[j] = 1;                       // i ⇒ ev ⇒ j
                }
            }
        }
        double s = applied ? 1.0 : -1.0;
        // mask = s * (P @ w - b) >= 0（Pw 已在应答前算好，此处复用）
        double tm_ = p4_now();
        mask.assign((size_t)nP, 1);
        bool all_true = true;
        int64_t rm = 0;
        for (int64_t i = 0; i < nP; i++) {
            bool keep = (s * (Pw[(size_t)i] - cut.b)) >= 0.0;
            if (!keep) { all_true = false; mask[(size_t)i] = 0; rm++; }
        }
        if (!all_true) {
            int64_t w2 = 0;
            for (int64_t i = 0; i < nP; i++) {
                if (!mask[(size_t)i]) continue;
                if (w2 != i) {
                    memcpy(&P[(size_t)w2 * d], &P[(size_t)i * d], (size_t)d * sizeof(double));
                    lab[(size_t)w2] = lab[(size_t)i];
                }
                w2++;
            }
            nP = w2;
        }
        p4_prof_add(&P4Prof::gemv, p4_now() - tm_);   // 过滤段计时（gemv 桶：与原口径同为 P@w+过滤合计的近似拆分）
        if (p4_dbg_on())
            fprintf(stderr, "MASK rm %lld nP %lld\n", (long long)rm, (long long)nP);
        // 约束链追加
        Wl.insert(Wl.end(), cut.w.begin(), cut.w.end());
        bl.push_back(cut.b);
        sl.push_back(s);
        m++;
        // guard = guard and (((W @ u_star - b) * side) >= -1e-12).all()
        Wu.assign((size_t)m, 0.0);
        np_gemv(Wl.data(), u_star.data(), m, d, Wu.data());
        for (int64_t j = 0; j < m; j++) {
            if (!(((Wu[(size_t)j] - bl[(size_t)j]) * sl[(size_t)j]) >= -1e-12)) {
                guard = false;
                break;
            }
        }
        // ---- 粒子补给 ----
        int64_t floor_n = std::max<int64_t>(2000, (int64_t)(pm.floor_frac * (double)nP0));
        if (nP < floor_n) {
            n_res++;
            int64_t target = std::max<int64_t>(floor_n * 2, (int64_t)(pm.target_frac * (double)nP0));
            if (nP == 0) {
                // lp_seed（scipy HiGHS）路径：check_lp_seed 已证 θ=0.15 全 6 集 600 trial 0 触发；
                // 一旦触发说明存在未建模分支，必须中止报告（逐位一致性无法保证）。
                fprintf(stderr, "FATAL: lp_seed branch hit (nP==0) — C++ port cannot reproduce scipy\n");
                abort();
            }
            std::vector<int64_t> pick = rng.choice_replace(nP, target);
            std::vector<double> Pp((size_t)target * d);
            for (int64_t i = 0; i < target; i++)
                memcpy(&Pp[(size_t)i * d], &P[(size_t)pick[(size_t)i] * d],
                       (size_t)d * sizeof(double));
            std::vector<double> Pn = p4_hit_and_run(Pp, target, Wl.data(), m, d,
                                                    bl.data(), sl.data(), pm.hr_steps, rng);
            if (p4_dbg_on())
                fprintf(stderr, "RES nP %lld target %lld ok %lld\n",
                        (long long)nP, (long long)target, (long long)target);
            p4_constraints_feasible(Pn.data(), target, Wl.data(), m, d,
                                    bl.data(), sl.data(), okmask);
            int64_t w2 = 0;
            for (int64_t i = 0; i < target; i++) {
                if (!okmask[(size_t)i]) continue;
                if (w2 != i)
                    memcpy(&Pn[(size_t)w2 * d], &Pn[(size_t)i * d], (size_t)d * sizeof(double));
                w2++;
            }
            if (w2 >= 100) {
                Pn.resize((size_t)w2 * d);
                P = std::move(Pn);
                nP = w2;
                p4_relabel(P.data(), nP, C, k, d, lab);
            }
            // len(Pn) < 100：保留旧 P/lab（与 Python 一致）
        }
        p4_prof_add(&P4Prof::interact, p4_now() - tq_);
    }
    if (!has_final) {  // qmax 触顶（或 cut None）→ 多数标签
        np_bincount(lab.data(), nP, k, counts.data());
        final_lab = np_argmax_i64(counts.data(), k);
    }
    if (p4_dbg_on())
        fprintf(stderr, "STOP final %lld Q %lld votes %lld nres %lld\n",
                (long long)final_lab, (long long)Q, (long long)votes, (long long)n_res);
    return {Q, votes, (int64_t)(final_lab == c_star ? 1 : 0), n_wrong, n_res};
}
