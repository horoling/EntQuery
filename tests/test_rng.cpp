// numpy 2.5.0 随机数层移植的逐位一致性测试。
// 读 tests/ref_rng/manifest.txt + <case>.bin，用 src/rng_np 重新生成并 memcmp。
// 编译（在 tests/ 目录下）：
//   c++ -O2 -std=c++17 test_rng.cpp ../src/rng_np.cpp -o test_rng -I../src
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "rng_np.hpp"

// zlib 兼容 CRC-32（ISO-HDLC：反射、poly 0xEDB88320、初值/终值异或全 1）
static uint32_t crc32_zlib(const std::string& s) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char c : s) {
        crc ^= c;
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static std::vector<double> read_doubles(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<double> v((size_t)sz / 8);
    if (sz && fread(v.data(), 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read %s\n", p.c_str());
        exit(2);
    }
    fclose(f);
    return v;
}

struct Case { std::string name; size_t len; };

// 按用例名重放同一抽取序列，返回待比对的 float64 序列
static std::vector<double> produce(const std::string& ds, uint32_t tag, int trial,
                                   int d, const std::string& kind) {
    const size_t dd = (size_t)d;
    if (kind == "u_star") {
        GeneratorNp g({42, 999, (uint64_t)trial, tag});
        return g.dirichlet_ones(dd);
    }
    if (kind == "init_exp1") {
        GeneratorNp g({42, 777, 0, tag});
        return g.exponential(1.0, 8192 * dd);
    }
    if (kind == "init_exp2") {
        GeneratorNp g({42, 777, 0, tag});
        g.exponential(1.0, 8192 * dd);  // 同一 rng 先消耗第一批
        return g.exponential(1.0, 1848 * dd);
    }
    if (kind == "rep_floyd") {
        GeneratorNp g({42, 0, 5, 15, tag});
        auto c = g.choice_no_replace(8192, 2000);
        return std::vector<double>(c.begin(), c.end());
    }
    if (kind == "rep_chrr_small") {
        GeneratorNp g({42, 0, 5, 15, tag});
        g.choice_no_replace(8192, 2000);  // 同一 rng 先消耗 Floyd 用例
        auto c = g.choice_replace(1000, 500);
        return std::vector<double>(c.begin(), c.end());
    }
    // 流3：严格按 numpy 消耗顺序
    GeneratorNp g({42, 0, 5, 15, tag});
    auto r1 = g.random(20);
    if (kind == "rep_rand1") return r1;
    auto nrm = g.standard_normal(48 * dd);
    if (kind == "rep_norm") return nrm;
    auto cnr = g.choice_no_replace(100000, 20000);
    if (kind == "rep_chnr") return std::vector<double>(cnr.begin(), cnr.end());
    auto r2 = g.random(20);
    if (kind == "rep_rand2") return r2;
    auto chr = g.choice_replace(60000, 30000);
    if (kind == "rep_chrr") return std::vector<double>(chr.begin(), chr.end());
    auto r3 = g.random(10);
    if (kind == "rep_rand3") return r3;
    fprintf(stderr, "unknown kind %s\n", kind.c_str());
    exit(2);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "ref_rng";
    FILE* f = fopen((dir + "/manifest.txt").c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open manifest\n"); return 2; }

    static const char* DATASETS[] = {"gas", "island", "2d100k", "car", "4d100k", "HTRU"};
    static const int DS_D[] = {2, 2, 2, 4, 4, 7};

    int pass = 0, fail = 0;
    char line[256];
    setvbuf(stdout, NULL, _IONBF, 0);
    while (fgets(line, sizeof line, f)) {
        char name[128];
        long len;
        if (sscanf(line, "%127s %ld", name, &len) != 2) continue;
        std::string cn(name);

        // 解析用例名：<kind 的一部分>_<dataset>_t<trial>
        std::string kind, ds, tstr;
        int d = -1;
        for (int i = 0; i < 6; i++) {
            std::string dsn = DATASETS[i];
            size_t p = cn.find(dsn);
            if (p != std::string::npos && d < 0) { ds = dsn; d = DS_D[i]; }
        }
        size_t tp = cn.rfind("_t");
        tstr = cn.substr(tp + 2);
        int trial = atoi(tstr.c_str());
        kind = cn.substr(0, tp);
        kind = kind.substr(0, kind.size() - ds.size() - 1);
        if (kind == "u_star") kind = "u_star";

        std::string tag_s = ds;
        uint32_t tag = crc32_zlib(tag_s) & 0x7FFFFFFFu;

        auto got = produce(ds, tag, trial, d, kind);
        auto ref = read_doubles(dir + "/" + cn + ".bin");
        bool ok = (got.size() == ref.size()) && (got.size() == (size_t)len);
        if (ok)
            for (size_t i = 0; i < ref.size() && ok; i++)
                if (memcmp(&got[i], &ref[i], 8) != 0) ok = false;
        printf("[%s] %s (%zu vals)\n", cn.c_str(), ok ? "BITWISE-OK" : "MISMATCH",
               ref.size());
        if (ok) pass++; else fail++;
    }
    fclose(f);
    printf("PASS %d / %d, FAIL %d\n", pass, pass + fail, fail);
    return fail ? 1 : 0;
}
