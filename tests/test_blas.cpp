// CPP4 前置：np_gemm_bF / np_gemv / np_ddot wrapper 对 ref 用例的逐位复验。
// 读 tests/ref/<case>.{meta,a,b,c_np}（spike_gemm.py dump：.a/.b/.c_np 均为行主逻辑序列化）
// 与 tests/ref_l3/dot_cases.bin（34 个 ddot/GEMV 用例）。
// 编译（在 tests/ 目录下）：
//   c++ -O2 -std=c++17 -ffp-contract=off test_blas.cpp -o test_blas -I../src -framework Accelerate
#include <Accelerate/Accelerate.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <filesystem>

#include "blas_np.hpp"

namespace fs = std::filesystem;

static std::vector<double> read_doubles(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<double> v(sz / 8);
    if (sz && fread(v.data(), 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", p.c_str()); exit(2); }
    fclose(f);
    return v;
}

int main(int argc, char** argv) {
    std::string ref = argc > 1 ? argv[1] : "ref";
    int pass = 0, fail = 0;
    setvbuf(stdout, NULL, _IONBF, 0);
    for (auto& e : fs::directory_iterator(ref)) {
        std::string p = e.path().string();
        if (p.size() < 5 || p.substr(p.size() - 5) != ".meta") continue;
        std::string base = p.substr(0, p.size() - 5);
        FILE* f = fopen(p.c_str(), "r");
        int m, ka, bn, n; char flags[4];
        if (fscanf(f, "%d %d %d %d %3s", &m, &ka, &bn, &n, flags) != 5) { fprintf(stderr, "bad meta %s\n", p.c_str()); exit(2); }
        fclose(f);
        std::string name = e.path().filename().string();
        name = name.substr(0, name.size() - 5);
        auto A = read_doubles(base + ".a");
        auto B = read_doubles(base + ".b");
        auto Cref = read_doubles(base + ".c_np");
        bool ok = false;
        if (flags[2] == '1') {  // fB：bF 路径（.b 已是逻辑 (ka,n) 行主序列化）
            std::vector<double> C((size_t)m * n), col((size_t)m * n);
            np_gemm_bF(A.data(), B.data(), m, ka, n, C.data(), col.data());
            ok = memcmp(C.data(), Cref.data(), Cref.size() * 8) == 0;
            printf("[%s] gemm_bF %s\n", name.c_str(), ok ? "BITWISE-OK" : "MISMATCH");
        } else if (flags[1] == '1') {  // bC：RM,NT,NT
            std::vector<double> C((size_t)m * n, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, ka,
                        1.0, A.data(), ka, B.data(), n, 0.0, C.data(), n);
            ok = memcmp(C.data(), Cref.data(), Cref.size() * 8) == 0;
            printf("[%s] gemm_bC %s\n", name.c_str(), ok ? "BITWISE-OK" : "MISMATCH");
        } else {
            printf("[%s] skipped (no validated path)\n", name.c_str());
            continue;
        }
        if (ok) pass++; else fail++;
    }

    // dot_cases.bin：kind=0 ddot / kind=1 GEMV
    {
        FILE* f = fopen("ref_l3/dot_cases.bin", "rb");
        if (!f) { printf("dot_cases.bin open fail\n"); return 1; }
        int64_t kind, nr, d;
        std::vector<double> M, v, res;
        while (fread(&kind, 8, 1, f) == 1 && fread(&nr, 8, 1, f) == 1 && fread(&d, 8, 1, f) == 1) {
            M.resize((size_t)(kind == 0 ? d : nr * d));
            v.resize((size_t)d);
            res.resize((size_t)(kind == 0 ? 1 : nr));
            if (fread(M.data(), 8, M.size(), f) != M.size()) return 1;
            if (fread(v.data(), 8, v.size(), f) != v.size()) return 1;
            if (fread(res.data(), 8, res.size(), f) != res.size()) return 1;
            if (kind == 0) {
                double y = np_ddot(M.data(), v.data(), d);
                if (memcmp(&y, res.data(), 8) == 0) pass++;
                else { fail++; printf("ddot MISMATCH d=%lld\n", (long long)d); }
            } else {
                std::vector<double> y((size_t)nr);
                np_gemv(M.data(), v.data(), nr, d, y.data());
                if (memcmp(y.data(), res.data(), (size_t)nr * 8) == 0) pass++;
                else { fail++; printf("gemv MISMATCH nr=%lld d=%lld\n", (long long)nr, (long long)d); }
            }
        }
        fclose(f);
    }
    printf("== pass=%d fail=%d ==\n", pass, fail);
    return fail ? 1 : 0;
}
