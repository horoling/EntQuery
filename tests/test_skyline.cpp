// CPP3 验收：load + skyline 的 C++ 逐位复刻，输出与
// scripts/cpp_port/dump_skyline_ref.py 同格式 bin，逐字节 cmp。
//
// 复刻要点（对应 p4_hybrid_geom.py load/skyline）：
// 1. load: np.loadtxt(dtype=float32) 的解析路径 = strtod（正确舍入 double）→(float)，
//    两段舍入与 numpy 的 str→double→float32 路径一致。
// 2. skyline: chunked BNL（CH=2048），stable argsort by -x0（tie 保原序），
//    支配 = all(s>=c) && any(s>c)（float32 IEEE 精确比较）。
// 3. np.unique(sky, axis=0)：numpy 将行 view 为 void，用 quicksort（memcmp 字节序）
//    排序后相邻去重保留首现；重复行字节相同 → 输出 = 唯一行按 memcmp 字典序的序列。
//    注意：输出行序是字节字典序，不是出现顺序。
//
// 用法: ./test_skyline <data.txt> <out.bin>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

static bool load_data(const char* path, std::vector<float>& X, int64_t& n, int64_t& d) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open fail: %s\n", path); return false; }
    long long nn, dd;
    if (fscanf(f, "%lld %lld", &nn, &dd) != 2) { fclose(f); return false; }
    n = nn; d = dd;
    X.resize((size_t)n * d);
    char buf[256];
    for (int64_t i = 0; i < n * d; ++i) {
        if (fscanf(f, "%255s", buf) != 1) { fclose(f); return false; }
        // str→double（正确舍入，同 Python float()）→ float32（就近舍入，同 np.float32）
        X[(size_t)i] = (float)strtod(buf, nullptr);
    }
    fclose(f);
    return true;
}

static void skyline(const std::vector<float>& X, int64_t n, int64_t d,
                    std::vector<float>& Cout) {
    // order = np.argsort(-X[:,0], kind="stable")：tie 保原索引序
    std::vector<int64_t> order((size_t)n);
    std::iota(order.begin(), order.end(), (int64_t)0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return -X[(size_t)a * d] < -X[(size_t)b * d];
    });

    std::vector<float> sky;         // (sky_rows, d)
    int64_t sky_rows = 0;
    const int64_t CH = 2048;
    std::vector<float> Cb, C2;
    std::vector<char> keep, skeep;

    for (int64_t s = 0; s < n; s += CH) {
        int64_t ce = std::min(s + CH, n);
        int64_t m = ce - s;
        Cb.resize((size_t)m * d);
        for (int64_t i = s; i < ce; ++i)
            memcpy(Cb.data() + (size_t)(i - s) * d, &X[(size_t)order[i] * d],
                   (size_t)d * sizeof(float));

        // keep &= ~((ge & gt).any(1))：c 被已入 sky 的某点支配则剔除
        keep.assign((size_t)m, 1);
        for (int64_t t = 0; t < sky_rows; t += CH) {
            int64_t te = std::min(t + CH, sky_rows);
            for (int64_t ci = 0; ci < m; ++ci) {
                if (!keep[ci]) continue;
                const float* cc = Cb.data() + (size_t)ci * d;
                for (int64_t si = t; si < te; ++si) {
                    const float* sr = sky.data() + (size_t)si * d;
                    bool ge = true, gt = false;
                    for (int64_t j = 0; j < d; ++j) {
                        if (sr[j] < cc[j]) { ge = false; break; }
                        if (sr[j] > cc[j]) gt = true;
                    }
                    if (ge && gt) { keep[ci] = 0; break; }
                }
            }
        }
        C2.clear();
        for (int64_t ci = 0; ci < m; ++ci)
            if (keep[ci])
                C2.insert(C2.end(), Cb.begin() + (size_t)ci * d,
                          Cb.begin() + (size_t)(ci + 1) * d);
        int64_t m2 = (int64_t)(C2.size() / d);

        // skeep &= ~((ge & gt).any(0))：sky 存活点被新 C 支配则剔除
        skeep.assign((size_t)sky_rows, 1);
        for (int64_t t = 0; t < m2; t += CH) {
            int64_t te = std::min(t + CH, m2);
            for (int64_t si = 0; si < sky_rows; ++si) {
                if (!skeep[si]) continue;
                const float* sr = sky.data() + (size_t)si * d;
                for (int64_t ci = t; ci < te; ++ci) {
                    const float* cr = C2.data() + (size_t)ci * d;
                    bool ge = true, gt = false;
                    for (int64_t j = 0; j < d; ++j) {
                        if (cr[j] < sr[j]) { ge = false; break; }
                        if (cr[j] > sr[j]) gt = true;
                    }
                    if (ge && gt) { skeep[si] = 0; break; }
                }
            }
        }
        std::vector<float> ns;
        ns.reserve((size_t)(sky_rows + m2) * d);
        for (int64_t si = 0; si < sky_rows; ++si)
            if (skeep[si])
                ns.insert(ns.end(), sky.begin() + (size_t)si * d,
                          sky.begin() + (size_t)(si + 1) * d);
        ns.insert(ns.end(), C2.begin(), C2.end());
        sky.swap(ns);
        sky_rows = (int64_t)(sky.size() / d);
    }

    // np.unique(sky, axis=0)：行 view 为 structured dtype(f0..fd-1)，hash 去重后
    // 按字段数值字典序排序（numpy 2.5 _arraysetops_impl.py：dtype = [(f'i', ar.dtype)]）。
    // 输出行序 = 数值字典序（非 memcmp 字节序）。
    std::vector<int64_t> uidx((size_t)sky_rows);
    std::iota(uidx.begin(), uidx.end(), (int64_t)0);
    std::sort(uidx.begin(), uidx.end(), [&](int64_t a, int64_t b) {
        const float* ra = sky.data() + (size_t)a * d;
        const float* rb = sky.data() + (size_t)b * d;
        for (int64_t j = 0; j < d; ++j) {
            if (ra[j] < rb[j]) return true;
            if (ra[j] > rb[j]) return false;
        }
        return false;
    });
    Cout.clear();
    Cout.reserve((size_t)sky_rows * d);
    const float* prev = nullptr;
    for (int64_t i = 0; i < sky_rows; ++i) {
        const float* r = sky.data() + (size_t)uidx[i] * d;
        if (prev && memcmp(prev, r, (size_t)d * sizeof(float)) == 0) continue;
        Cout.insert(Cout.end(), r, r + d);
        prev = r;
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <data.txt> <out.bin>\n", argv[0]); return 2; }
    std::vector<float> X;
    int64_t n, d;
    if (!load_data(argv[1], X, n, d)) { fprintf(stderr, "load fail\n"); return 1; }
    std::vector<float> C;
    skyline(X, n, d, C);
    int64_t k = (int64_t)(C.size() / d);

    FILE* f = fopen(argv[2], "wb");
    if (!f) { fprintf(stderr, "open out fail\n"); return 1; }
    fwrite(&n, 8, 1, f); fwrite(&d, 8, 1, f);
    fwrite(X.data(), sizeof(float), (size_t)n * d, f);
    fwrite(&k, 8, 1, f); fwrite(&d, 8, 1, f);
    fwrite(C.data(), sizeof(float), (size_t)k * d, f);
    fclose(f);
    printf("%s: X=%lldx%lld skyline=%lldx%lld -> %s\n", argv[1],
           (long long)n, (long long)d, (long long)k, (long long)d, argv[2]);
    return 0;
}
