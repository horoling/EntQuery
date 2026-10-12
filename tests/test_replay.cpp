// CPP4 验收驱动：p4_hybrid_geom.py main() 的种子流逐位复刻（lam/control 臂族）。
// 种子流：u_star=[seed,999,trial,tag].dirichlet(ones(d))；
//         P0,lab0=init_particles(rng=[seed,777,trial,tag])；
//         每问流=[seed,trial,ARM_ID,int(theta*100),tag]；tag=crc32(name)&0x7FFFFFFF。
// 全部种子流 pertrial 派生（无跨 trial 共享 RNG 状态）→ --par 任意线程数结果逐位不变。
// 用法：test_replay <name> <data.txt> --out <csv> [--trials 100] [--thetas 0.15]
//       [--arm lam2] [--particles 100000] [--seed 42] [--qmax 120] [--skybin <bin>]
//       [--adj-2d] d=2 时只考虑上包络相邻问题对（内部自动计算，免 --adj 文件；d≠2 报错）
//       [--skybin] 调试用：从 ref_sky bin 读 C（跳过 txt→skyline），隔离引擎与预处理。
//       [--par N] trial 间并行（默认=min(hc,8)；1=串行；>1 时 GEMM 核内线程自动降 1）
// env P4_SPRT_DELTA（默认 1e-3，同 Python）。
// 编译（在 tests/ 目录下）：
//   c++ -O2 -std=c++17 -ffp-contract=off test_replay.cpp ../src/rng_np.cpp \
//       -o test_replay -I../src -framework Accelerate
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <array>
#include <mutex>
#include <thread>
#include <atomic>
#include <string>
#include <vector>

#include "rng_np.hpp"
#include "np_math.hpp"
#include "blas_np.hpp"
#include "skyline_np.hpp"
#include "p4_replay.hpp"

// 调试探针开关（p4_replay.hpp extern）：>=0 时该 trial 的重放逐问打印到 stderr
int64_t P4_DBG_ON = -1;
P4Prof P4_PROF;
std::mutex P4_PROF_MTX;
int64_t P4_AMX_THREADS = 0;

// zlib 兼容 CRC-32（同 test_rng.cpp）
static uint32_t crc32_zlib(const std::string& s) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char c : s) {
        crc ^= c;
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

// Python str(float) 的受限版（0.0→"0.0"，0.15→"0.15"，0.05→"0.05"）
static std::string theta_str(double t) {
    if (t == 0.0) return "0.0";
    char buf[32];
    snprintf(buf, sizeof buf, "%g", t);
    return buf;
}

// ref_sky bin（dump_skyline_ref.py 格式）：n,i64 d,i64 X(n*d f32) k,i64 d,i64 C(k*d f32)
static bool load_skybin(const char* path, int64_t& k, int64_t& d, std::vector<float>& C) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    int64_t n, d2;
    if (fread(&n, 8, 1, f) != 1 || fread(&d2, 8, 1, f) != 1) { fclose(f); return false; }
    std::vector<float> X((size_t)n * d2);
    if (fread(X.data(), sizeof(float), (size_t)n * d2, f) != (size_t)(n * d2)) { fclose(f); return false; }
    if (fread(&k, 8, 1, f) != 1 || fread(&d, 8, 1, f) != 1) { fclose(f); return false; }
    C.resize((size_t)k * d);
    if (fread(C.data(), sizeof(float), (size_t)k * d, f) != (size_t)(k * d)) { fclose(f); return false; }
    fclose(f);
    (void)d2;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <name> <data.txt|skybin> [flags]\n", argv[0]); return 2; }
    std::string name = argv[1], datapath = argv[2];
    std::string out = "out_replay.csv", arm = "lam2", thetas_s = "0.15", skybin;
    std::string cutlog_out, cutlog_in, adjfile, dumpC;
    bool adj_2d = false;
    int64_t trials = 100, particles = 100000, seed = 42, qmax = 120, dbg_trial = -1, par = 0;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return argv[++i]; };
        if (a == "--out") out = next();
        else if (a == "--trials") trials = atoll(next());
        else if (a == "--thetas") thetas_s = next();
        else if (a == "--arm") arm = next();
        else if (a == "--particles") particles = atoll(next());
        else if (a == "--seed") seed = atoll(next());
        else if (a == "--qmax") qmax = atoll(next());
        else if (a == "--skybin") skybin = next();
        else if (a == "--debug-trial") dbg_trial = atoll(next());
        else if (a == "--par") par = atoll(next());
        else if (a == "--cutlog-out") cutlog_out = next();
        else if (a == "--cutlog-in") cutlog_in = next();
        else if (a == "--adj") adjfile = next();
        else if (a == "--adj-2d") adj_2d = true;
        else if (a == "--dump-C") dumpC = next();
        else { fprintf(stderr, "unknown flag %s\n", a.c_str()); return 2; }
    }

    // ARM_ID / lam（p4_hybrid_geom.py ARM_ID 表；20+ = 先验/选题实验臂）
    int64_t arm_id; double lam;
    P4ScoreMode score_mode = P4_SM_ENTROPY;
    bool adapt_thr = false;
    bool use_adj = false;
    if (arm == "control") { arm_id = 2; lam = 0.0; }
    else if (arm == "lam05") { arm_id = 4; lam = 0.5; }
    else if (arm == "lam1") { arm_id = 8; lam = 1.0; }
    else if (arm == "lam2") { arm_id = 5; lam = 2.0; }
    else if (arm == "lam4") { arm_id = 9; lam = 4.0; }
    else if (arm == "lam8") { arm_id = 10; lam = 8.0; }
    else if (arm == "lam16") { arm_id = 11; lam = 16.0; }
    else if (arm == "erisk2") { arm_id = 20; lam = 2.0; score_mode = P4_SM_ERISK; }
    else if (arm == "erisk4") { arm_id = 21; lam = 4.0; score_mode = P4_SM_ERISK; }
    else if (arm == "dsm2") { arm_id = 22; lam = 2.0; score_mode = P4_SM_ENTROPY_SMOOTH; }
    else if (arm == "adapt0") { arm_id = 23; lam = 0.0; adapt_thr = true; }
    else if (arm == "adapt2") { arm_id = 24; lam = 2.0; adapt_thr = true; }
    else if (arm == "mech0") { arm_id = 30; lam = 2.0; }   // 选刀同 lam2 的对照臂（arm_id 换种波动基线/配对重放）
    else if (arm == "adj2") { arm_id = 25; lam = 2.0; use_adj = true; }
    else { fprintf(stderr, "unsupported arm %s（hybrid/softb 未移植）\n", arm.c_str()); return 2; }

    // 解析 thetas
    std::vector<double> thetas;
    {
        size_t p = 0;
        while (p < thetas_s.size()) {
            size_t q = thetas_s.find(',', p);
            if (q == std::string::npos) q = thetas_s.size();
            thetas.push_back(strtod(thetas_s.substr(p, q - p).c_str(), nullptr));
            p = q + 1;
        }
    }

    // P4_SPRT_DELTA
    double delta = 1e-3;
    if (const char* e = getenv("P4_SPRT_DELTA")) delta = strtod(e, nullptr);
    P4Params pm;
    pm.sprt_delta = delta;
    pm.qmax = qmax;
    pm.score_mode = score_mode;
    pm.adapt_thr = adapt_thr;

    // 数据 → C（预处理计时：load+skyline，一次性）
    int64_t k = 0, d = 0;
    std::vector<float> C;
    double t_prep = 0.0;
    {
        double tp0 = p4_now();
        if (!skybin.empty()) {
            if (!load_skybin(skybin.c_str(), k, d, C)) { fprintf(stderr, "skybin load fail\n"); return 1; }
        } else {
            std::vector<float> X;
            int64_t n;
            if (!np_load_data(datapath.c_str(), X, n, d)) { fprintf(stderr, "load fail\n"); return 1; }
            np_skyline(X, n, d, C);
            k = (int64_t)(C.size() / d);
        }
        t_prep = p4_now() - tp0;
    }

    // --dump-C：导出与实验同源的 C 矩阵（Python 邻接预计算输入），导出即退出
    if (!dumpC.empty()) {
        FILE* df = fopen(dumpC.c_str(), "w");
        if (!df) { fprintf(stderr, "dump-C open fail\n"); return 1; }
        fprintf(df, "%lld %lld\n", (long long)k, (long long)d);
        for (int64_t i = 0; i < k; i++) {
            for (int64_t j = 0; j < d; j++)
                fprintf(df, j ? " %.9g" : "%.9g", (double)C[(size_t)i * d + j]);
            fprintf(df, "\n");
        }
        fclose(df);
        fprintf(stderr, "dumped C to %s (k=%lld d=%lld)\n", dumpC.c_str(), (long long)k, (long long)d);
        return 0;
    }

    // --adj-2d：d=2 时内部计算上包络（upper envelope）相邻对并填 adjmat（免 --adj 文件）。
    // 包络持有序列逐字复刻对照脚本 adj_only.py 的 envelope_order：
    // 得分线 value(u)=u*x+(1-u)*y → 斜率 m=x−y、截距 b=y；m 升序、同 m 取大 b 先
    // （lexsort((-b, m))）；栈内新线与次栈顶交点不晚于栈顶与次栈顶交点则弹栈顶；
    // 单元素遇平行线弹栈（IEEE 语义：x/0=±inf、0/0=NaN，与 numpy 标量一致）。
    std::vector<unsigned char> adj2d_mat;
    if (adj_2d) {
        if (!adjfile.empty()) { fprintf(stderr, "--adj-2d 与 --adj 互斥\n"); return 2; }
        if (d != 2) { fprintf(stderr, "--adj-2d 仅支持 d=2（当前 d=%lld）\n", (long long)d); return 2; }
        std::vector<int64_t> order((size_t)k);
        std::vector<double> mv((size_t)k), bv((size_t)k);
        for (int64_t i = 0; i < k; i++) {
            mv[(size_t)i] = (double)C[(size_t)i * 2] - (double)C[(size_t)i * 2 + 1];
            bv[(size_t)i] = (double)C[(size_t)i * 2 + 1];
            order[(size_t)i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](int64_t p, int64_t q) {
            if (mv[(size_t)p] != mv[(size_t)q]) return mv[(size_t)p] < mv[(size_t)q];
            return bv[(size_t)p] > bv[(size_t)q];
        });
        std::vector<int64_t> keep;
        for (int64_t i : order) {
            while (keep.size() >= 2) {
                int64_t i1 = keep[keep.size() - 1], i2 = keep[keep.size() - 2];
                double u_new = (bv[(size_t)i2] - bv[(size_t)i]) / (mv[(size_t)i] - mv[(size_t)i2]);
                double u_old = (bv[(size_t)i2] - bv[(size_t)i1]) / (mv[(size_t)i1] - mv[(size_t)i2]);
                if (u_new <= u_old) keep.pop_back();
                else break;
            }
            while (keep.size() == 1 && fabs(mv[(size_t)keep[0]] - mv[(size_t)i]) < 1e-15)
                keep.pop_back();
            keep.push_back(i);
        }
        // 邻接矩阵 = 包络序连续对（对称，布局同 --adj 文件路径）
        adj2d_mat.assign((size_t)k * k, 0);
        for (size_t e = 0; e + 1 < keep.size(); e++) {
            int64_t x = keep[e], y = keep[e + 1];
            adj2d_mat[(size_t)x * k + y] = 1; adj2d_mat[(size_t)y * k + x] = 1;
        }
        pm.adjmat = adj2d_mat.data();
        fprintf(stderr, "adj-2d envelope: %zu pairs (k=%lld)\n", keep.size() - 1, (long long)k);
    }

    // --adj：加载邻接对表（compute_adjacency.py 输出：首行 "k d na"，随后 na 行 "a b"）
    std::vector<unsigned char> adjmat;
    if (use_adj) {
        if (adjfile.empty()) { fprintf(stderr, "arm %s 需要 --adj <file>\n", arm.c_str()); return 2; }
        FILE* af = fopen(adjfile.c_str(), "r");
        if (!af) { fprintf(stderr, "adj open fail\n"); return 1; }
        int64_t ak = 0, ad = 0, na = 0;
        if (fscanf(af, "%lld %lld %lld", &ak, &ad, &na) != 3 || ak != k || ad != d) {
            fprintf(stderr, "adj k/d mismatch (file %lld/%lld vs C %lld/%lld)\n",
                    (long long)ak, (long long)ad, (long long)k, (long long)d);
            fclose(af); return 1;
        }
        adjmat.assign((size_t)ak * ak, 0);
        for (int64_t e = 0; e < na; e++) {
            int64_t x, y;
            if (fscanf(af, "%lld %lld", &x, &y) != 2 || x < 0 || y < 0 || x >= k || y >= k) {
                fprintf(stderr, "adj bad pair at %lld\n", (long long)e); fclose(af); return 1;
            }
            adjmat[(size_t)x * k + y] = 1; adjmat[(size_t)y * k + x] = 1;
        }
        fclose(af);
        pm.adjmat = adjmat.data();
        fprintf(stderr, "adj loaded: %lld pairs (k=%lld)\n", (long long)na, (long long)k);
    }

    uint32_t tag = crc32_zlib(name) & 0x7FFFFFFFu;
    // --par 默认 = min(hardware_concurrency, 8)；>1 时 GEMM 核内线程降 1（防 N×8 超订阅）
    if (par <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        par = (int64_t)(hc ? hc : 1);
        if (par > 8) par = 8;
    }
    if (par > 1) P4_AMX_THREADS = 1;
    fprintf(stderr, "=== P4 replay %s: |skyline|=%lld d=%lld N=%lld trials=%lld arm=%s(=%lld) "
            "thetas=%s delta=%g par=%lld ===\n", name.c_str(), (long long)k, (long long)d,
            (long long)particles, (long long)trials, arm.c_str(), (long long)arm_id,
            thetas_s.c_str(), delta, (long long)par);

    // 外生刀序列（配对实验）：cutlog-in 读入 per-trial 刀序列（trial,qidx,pa,pb,applied）
    std::vector<std::vector<std::array<int64_t,3>>> extlog;
    if (!cutlog_in.empty()) {
        FILE* lf = fopen(cutlog_in.c_str(), "r");
        if (!lf) { fprintf(stderr, "cutlog open fail\n"); return 1; }
        char line[128];
        while (fgets(line, sizeof line, lf)) {
            int64_t tr, qi, pa, pb; int ap;
            if (sscanf(line, "%lld,%lld,%lld,%lld,%d", &tr, &qi, &pa, &pb, &ap) != 5) continue;
            if ((size_t)tr >= extlog.size()) extlog.resize((size_t)tr + 1);
            extlog[(size_t)tr].push_back({pa, pb, (int64_t)ap});
        }
        fclose(lf);
        if ((int64_t)extlog.size() < trials) {
            fprintf(stderr, "cutlog has %zu trials < --trials %lld\n", extlog.size(), (long long)trials);
            return 1;
        }
    }
    FILE* cutlog_f = cutlog_out.empty() ? nullptr : fopen(cutlog_out.c_str(), "w");
    if (cutlog_f) fprintf(cutlog_f, "trial,qidx,pa,pb\n");
    std::mutex cutlog_mtx;
    if (cutlog_f && thetas.size() > 1) { fprintf(stderr, "cutlog-out 支持单 theta\n"); return 1; }

    double tw0 = p4_now();
    FILE* f = fopen(out.c_str(), "w");
    if (!f) { fprintf(stderr, "open out fail\n"); return 1; }
    fprintf(f, "trial,arm,theta,questions,votes,correct,n_wrong,n_resample\n");

    // trial 间零共享 RNG 状态（种子流 pertrial 派生）→ 并行结果与串行逐位一致
    const size_t nth = thetas.size();
    std::vector<P4Result> res((size_t)trials * nth);
    std::atomic<int64_t> next_trial{0}, done_trial{0};
    auto run_trial = [&](int64_t trial) {
        std::vector<double> u_star, P0;
        std::vector<int32_t> lab0;
        GeneratorNp g_u({(uint64_t)seed, 999, (uint64_t)trial, tag});
        u_star = g_u.dirichlet_ones((size_t)d);
        GeneratorNp g_p({(uint64_t)seed, 777, (uint64_t)trial, tag});
        p4_init_particles(C.data(), k, d, particles, g_p, P0, lab0);
        if (par == 1 && trial == dbg_trial) {
            uint64_t px = 0;
            for (size_t i = 0; i < P0.size(); i++) {
                uint64_t b; memcpy(&b, &P0[i], 8); px ^= b;
            }
            uint32_t lx = 0;
            for (size_t i = 0; i < lab0.size(); i++) {
                uint32_t b; memcpy(&b, &lab0[i], 4); lx ^= b;
            }
            fprintf(stderr, "INIT labx %x px %llx p00 %a p01 %a labfirst %d %d %d %d %d %d %d %d\n",
                    lx, (unsigned long long)px, P0[0], P0[1],
                    lab0[0], lab0[1], lab0[2], lab0[3], lab0[4], lab0[5], lab0[6], lab0[7]);
        }
        for (size_t ti = 0; ti < nth; ti++) {
            double theta = thetas[ti];
            GeneratorNp rng({(uint64_t)seed, (uint64_t)trial, (uint64_t)arm_id,
                             (uint64_t)(int64_t)(theta * 100.0), tag});
            P4_DBG_ON = (par == 1 && trial == dbg_trial) ? trial : -1;
            P4ExtCuts ext;
            P4ExtCuts* extp = nullptr;
            if (cutlog_f) {                                  // 导出：正常选刀并记录
                ext.record = true;
                extp = &ext;
            } else if (!cutlog_in.empty()) {                 // 重放：按外生序列取刀+固定裁决
                for (auto& tr3 : extlog[(size_t)trial]) {
                    ext.pa.push_back(tr3[0]); ext.pb.push_back(tr3[1]);
                    ext.applied.push_back((char)tr3[2]);
                }
                extp = &ext;
            }
            P4Result r = p4_run_replay(C.data(), k, d, u_star, lam, theta,
                                       P0, lab0, rng, pm, extp);
            if (cutlog_f) {
                std::lock_guard<std::mutex> lk(cutlog_mtx);
                for (size_t qi = 0; qi < ext.pa.size(); qi++)
                    fprintf(cutlog_f, "%lld,%zu,%lld,%lld,%d\n", (long long)trial, qi,
                            (long long)ext.pa[qi], (long long)ext.pb[qi], ext.applied[qi]);
            }
            P4_DBG_ON = -1;
            res[(size_t)trial * nth + ti] = r;
        }
    };
    auto worker = [&]() {
        for (;;) {
            int64_t t = next_trial.fetch_add(1);
            if (t >= trials) break;
            run_trial(t);
            int64_t dn = done_trial.fetch_add(1) + 1;
            if (dn % 10 == 0)
                fprintf(stderr, "  progress %lld/%lld\n", (long long)dn, (long long)trials);
        }
    };
    if (par == 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        for (int64_t t = 0; t < par; t++) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }

    // 保序输出（trial 升序 × theta 升序，与串行版格式一致）
    for (int64_t trial = 0; trial < trials; trial++) {
        for (size_t ti = 0; ti < nth; ti++) {
            P4Result r = res[(size_t)trial * nth + ti];
            fprintf(f, "%lld,%s,%s,%lld,%lld,%lld,%lld,%lld\n",
                    (long long)trial, arm.c_str(), theta_str(thetas[ti]).c_str(),
                    (long long)r.questions, (long long)r.votes, (long long)r.correct,
                    (long long)r.n_wrong, (long long)r.n_resample);
        }
    }
    fclose(f);
    if (cutlog_f) fclose(cutlog_f);
    // 简明计时汇总（Q=总交互数/票数口径，与 p4_hybrid_geom.py 汇总一致；
    // interact 为 CPU 累计：串行 = wall，并行时 ÷par 才是每题可比口径）
    {
        int64_t tv = 0;
        for (size_t i = 0; i < res.size(); i++) tv += res[i].votes;
        double eff_par = (par > 1) ? (double)par : 1.0;
        double interact_wall = P4_PROF.interact / eff_par;
        fprintf(stderr, "[timing] prep=%.2fs | per-q=%.1fus (Q=%.2f) | interact/trial=%.0fms\n",
                t_prep, P4_PROF.interact / (double)tv * 1e6 / eff_par,
                (double)tv / (double)trials, interact_wall / (double)trials * 1e3);
    }
    fprintf(stderr, "wall %.1fs\n", p4_now() - tw0);
    if (getenv("P4_PROFILE"))
        fprintf(stderr, "PROFILE init %.2f choose %.2f gemv %.2f hr %.2f relabel %.2f "
                "feas %.2f uniq %.2f\n",
                P4_PROF.init, P4_PROF.choose, P4_PROF.gemv, P4_PROF.hr,
                P4_PROF.relabel, P4_PROF.feas, P4_PROF.uniq);
    fprintf(stderr, "done -> %s\n", out.c_str());
    return 0;
}
