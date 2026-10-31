// numpy 2.5.0 随机数生成层逐位精确移植（bitwise-exact port）。
// 覆盖: SeedSequence + PCG64 + Generator{random, exponential, standard_normal,
//       dirichlet(ones), choice(replace=False/True, p=None)}。
// 算法出处见 src/RNG_NOTES.md。仅供 cpp/replay 重放使用，勿做通用 RNG。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// numpy.random.SeedSequence（bit_generator.pyx）
// entropy: 每个非负 int 的 < 2^64 字；内部按 _int_to_uint32_array 取低字在前。
class SeedSequenceNp {
public:
    explicit SeedSequenceNp(const std::vector<uint64_t>& entropy);
    // 返回 n_words 个 uint32（对齐 numpy generate_state(n, np.uint32)）。
    std::vector<uint32_t> generate_state(size_t n_words) const;

private:
    std::vector<uint32_t> entropy_words_;  // _coerce_to_uint32_array 结果
    size_t pool_size_ = 4;                 // DEFAULT_POOL_SIZE
};

// numpy PCG64（src/pcg64/pcg64.h: XSL-RR 128/64，setseq）
class PCG64Np {
public:
    // 等价 PCG64(SeedSequence): generate_state(4, np.uint64) -> seed/inc。
    void seed_from_sseq(const SeedSequenceNp& sseq);

    uint64_t next_uint64();
    uint32_t next_uint32();  // 带 has_uint32 高半字缓存（pcg64_next32）
    double   next_double();  // (next_uint64 >> 11) * 2^-53（uint64_to_double）

    // distributions.c: random_bounded_uint64（use_masked=false 时走 Lemire）
    uint64_t random_bounded_uint64(uint64_t off, uint64_t rng, uint64_t mask,
                                   bool use_masked);
    // distributions.c: random_bounded_uint64_fill（Generator.integers 标量路径）
    void random_bounded_uint64_fill(uint64_t off, uint64_t rng, size_t cnt,
                                    bool use_masked, uint64_t* out);

private:
    void step_();                 // state = state * MUL + inc (mod 2^128)
    uint64_t output_xsl_rr_();    // rotr64(high ^ low, high >> 58)

    __uint128_t state_ = 0;
    __uint128_t inc_ = 0;
    int has_uint32_ = 0;         // pcg64_state 缓存标志，跨调用持久
    uint32_t uinteger_ = 0;

    uint32_t lemire32_(uint32_t rng);  // buffered_bounded_lemire_uint32
    uint64_t lemire64_(uint64_t rng);  // bounded_lemire_uint64
};

// numpy.random.Generator 的所需子集（接口语义按 numpy 抽取顺序）
class GeneratorNp {
public:
    explicit GeneratorNp(const std::vector<uint64_t>& entropy);  // default_rng(entropy)

    // rng.random() / rng.random(n) —— [0,1) double
    double random();
    std::vector<double> random(size_t n);

    // rng.exponential(scale, size=n) —— 行主序连续 n*scale... 连续 n 个 draw
    std::vector<double> exponential(double scale, size_t n);

    // rng.standard_normal(n) —— ziggurat
    std::vector<double> standard_normal(size_t n);

    // rng.dirichlet(np.ones(d)) —— standard_gamma(1.0) 逐维 + 顺序累加 + 乘倒数
    std::vector<double> dirichlet_ones(size_t d);

    // rng.choice(pop_size, size, replace=False)（p=None, shuffle=True 默认）
    // 覆盖 tail-shuffle 与 Floyd 两条分支
    std::vector<int64_t> choice_no_replace(int64_t pop_size, int64_t size);

    // rng.choice(pop_size, size, replace=True)（p=None）→ integers(0, pop)
    std::vector<int64_t> choice_replace(int64_t pop_size, int64_t size);

private:
    PCG64Np bg_;

    // distributions.c 对应物（double 精度路径）
    double random_standard_exponential_();
    double random_standard_normal_();
    double random_standard_gamma_(double shape);

    // _generator.pyx: _shuffle_int(bitgen, n, first, data)
    void shuffle_int_(int64_t n, int64_t first, int64_t* data);
};
