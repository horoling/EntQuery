// numpy 2.5.0 随机数层逐位移植实现。逐函数对照的 numpy 出处见 RNG_NOTES.md。
#include "rng_np.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "ziggurat_tables_np.h"  // numpy/random/src/distributions/ziggurat_constants.h 原样拷贝

namespace {

inline uint32_t mul32(uint32_t a, uint32_t b) { return (uint32_t)(a * b); }

inline uint64_t rotr64(uint64_t v, unsigned r) {
    r &= 63u;
    return (v >> r) | (v << ((0u - r) & 63u));
}

// numpy/random/_generator.pyx 与 distributions.c 共用的掩码生成
inline uint64_t gen_mask(uint64_t max_val) {
    uint64_t mask = max_val;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    return mask;
}

}  // namespace

// ---------------- SeedSequenceNp ----------------
// bit_generator.pyx: _int_to_uint32_array / _coerce_to_uint32_array
SeedSequenceNp::SeedSequenceNp(const std::vector<uint64_t>& entropy) {
    for (uint64_t v : entropy) {
        if (v == 0) {
            entropy_words_.push_back(0u);
            continue;
        }
        while (v > 0) {  // 低位字在前
            entropy_words_.push_back((uint32_t)(v & 0xFFFFFFFFULL));
            v >>= 32;
        }
    }
}

// bit_generator.pyx: mix_entropy + generate_state（uint32 路径）
std::vector<uint32_t> SeedSequenceNp::generate_state(size_t n_words) const {
    static const uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u;
    static const uint32_t INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
    static const uint32_t MIX_MULT_L = 0xca01f9ddu, MIX_MULT_R = 0x4973f715u;
    const uint32_t XSHIFT = 16;

    uint32_t hash_const = INIT_A;
    auto hashmix = [&](uint32_t value) -> uint32_t {
        value ^= hash_const;
        hash_const = mul32(hash_const, MULT_A);
        value = mul32(value, hash_const);
        value ^= value >> XSHIFT;
        return value;
    };
    auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
        uint32_t r = mul32(MIX_MULT_L, x) - mul32(MIX_MULT_R, y);
        r ^= r >> XSHIFT;
        return r;
    };

    uint32_t pool[4] = {0u, 0u, 0u, 0u};
    for (size_t i = 0; i < pool_size_; i++) {
        pool[i] = (i < entropy_words_.size()) ? hashmix(entropy_words_[i])
                                              : hashmix(0u);
    }
    for (size_t i_src = 0; i_src < pool_size_; i_src++) {
        for (size_t i_dst = 0; i_dst < pool_size_; i_dst++) {
            if (i_src != i_dst)
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
        }
    }
    for (size_t i_src = pool_size_; i_src < entropy_words_.size(); i_src++) {
        for (size_t i_dst = 0; i_dst < pool_size_; i_dst++) {
            pool[i_dst] = mix(pool[i_dst], hashmix(entropy_words_[i_src]));
        }
    }

    std::vector<uint32_t> state(n_words);
    uint32_t hc = INIT_B;
    for (size_t i = 0; i < n_words; i++) {
        uint32_t dv = pool[i % pool_size_];  // cycle(self.pool)
        dv ^= hc;
        hc = mul32(hc, MULT_B);
        dv = mul32(dv, hc);
        dv ^= dv >> XSHIFT;
        state[i] = dv;
    }
    return state;
}

// ---------------- PCG64Np ----------------
// pcg64.h: PCG_DEFAULT_MULTIPLIER_128 = 0x2360ed051fc65da44385df649fccf645
static const __uint128_t PCG_DEFAULT_MULTIPLIER =
    ((__uint128_t)2549297995355413924ULL << 64) | 4865540595714422341ULL;

inline void PCG64Np::step_() { state_ = state_ * PCG_DEFAULT_MULTIPLIER + inc_; }

inline uint64_t PCG64Np::output_xsl_rr_() {
    const uint64_t hi = (uint64_t)(state_ >> 64);
    const uint64_t lo = (uint64_t)state_;
    return rotr64(hi ^ lo, (unsigned)(hi >> 58));
}

// _pcg64.pyx: generate_state(4, np.uint64) -> seed=val[0..1], inc=val[2..3]
// pcg64.c pcg64_set_seed + pcg64.h pcg_setseq_128_srandom_r
void PCG64Np::seed_from_sseq(const SeedSequenceNp& sseq) {
    std::vector<uint32_t> w = sseq.generate_state(8);  // 4 个 <u8（LE 拼接）
    uint64_t v[4];
    for (int k = 0; k < 4; k++)
        v[k] = (uint64_t)w[2 * k] | ((uint64_t)w[2 * k + 1] << 32);

    const __uint128_t initstate = ((__uint128_t)v[0] << 64) | v[1];
    const __uint128_t initseq = ((__uint128_t)v[2] << 64) | v[3];

    state_ = 0;
    inc_ = (initseq << 1) | 1;
    step_();
    state_ += initstate;
    step_();
    has_uint32_ = 0;  // _reset_state_variables
    uinteger_ = 0;
}

inline uint64_t PCG64Np::next_uint64() { step_(); return output_xsl_rr_(); }

// pcg64.h pcg64_next32：先返回低 32 位，缓存高 32 位
inline uint32_t PCG64Np::next_uint32() {
    if (has_uint32_) {
        has_uint32_ = 0;
        return uinteger_;
    }
    const uint64_t next = next_uint64();
    has_uint32_ = 1;
    uinteger_ = (uint32_t)(next >> 32);
    return (uint32_t)(next & 0xffffffffu);
}

// _common.pxd uint64_to_double
inline double PCG64Np::next_double() {
    return (double)(next_uint64() >> 11) * (1.0 / 9007199254740992.0);
}

// distributions.c bounded_lemire_uint64
inline uint64_t PCG64Np::lemire64_(uint64_t rng) {
    const uint64_t rng_excl = rng + 1;
    __uint128_t m = (__uint128_t)next_uint64() * rng_excl;
    uint64_t leftover = (uint64_t)m;
    if (leftover < rng_excl) {
        const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
        while (leftover < threshold) {
            m = (__uint128_t)next_uint64() * rng_excl;
            leftover = (uint64_t)m;
        }
    }
    return (uint64_t)(m >> 64);
}

// distributions.c buffered_bounded_lemire_uint32（buf/bcnt 实际未用）
inline uint32_t PCG64Np::lemire32_(uint32_t rng) {
    const uint32_t rng_excl = rng + 1;
    uint64_t m = (uint64_t)next_uint32() * rng_excl;
    uint32_t leftover = (uint32_t)m;
    if (leftover < rng_excl) {
        const uint32_t threshold = (UINT32_MAX - rng) % rng_excl;
        while (leftover < threshold) {
            m = (uint64_t)next_uint32() * rng_excl;
            leftover = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

// distributions.c random_bounded_uint64
uint64_t PCG64Np::random_bounded_uint64(uint64_t off, uint64_t rng,
                                        uint64_t mask, bool use_masked) {
    (void)mask;  // use_masked=false 时 mask 不参与（numpy Generator 固定 false）
    if (rng == 0) {
        return off;
    } else if (rng <= 0xFFFFFFFFULL) {
        if (rng == 0xFFFFFFFFULL)
            return off + (uint64_t)next_uint32();
        return use_masked ? off  /* 本项目不使用 masked 路径 */
                          : off + (uint64_t)lemire32_((uint32_t)rng);
    } else if (rng == 0xFFFFFFFFFFFFFFFFULL) {
        return off + next_uint64();
    }
    return use_masked ? off : off + lemire64_(rng);
}

// distributions.c random_bounded_uint64_fill（仅 Lemire 路径，masked 未用）
void PCG64Np::random_bounded_uint64_fill(uint64_t off, uint64_t rng, size_t cnt,
                                         bool use_masked, uint64_t* out) {
    if (rng == 0) {
        for (size_t i = 0; i < cnt; i++) out[i] = off;
        return;
    }
    if (rng <= 0xFFFFFFFFULL) {
        if (rng == 0xFFFFFFFFULL) {
            for (size_t i = 0; i < cnt; i++)
                out[i] = off + (uint64_t)next_uint32();
        } else {
            for (size_t i = 0; i < cnt; i++)
                out[i] = off + (use_masked ? 0 : (uint64_t)lemire32_((uint32_t)rng));
        }
        return;
    }
    if (rng == 0xFFFFFFFFFFFFFFFFULL) {
        for (size_t i = 0; i < cnt; i++) out[i] = off + next_uint64();
        return;
    }
    for (size_t i = 0; i < cnt; i++)
        out[i] = off + (use_masked ? 0 : lemire64_(rng));
}

// ---------------- GeneratorNp ----------------
GeneratorNp::GeneratorNp(const std::vector<uint64_t>& entropy) {
    SeedSequenceNp sseq(entropy);
    bg_.seed_from_sseq(sseq);
}

double GeneratorNp::random() { return bg_.next_double(); }

std::vector<double> GeneratorNp::random(size_t n) {
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = bg_.next_double();
    return out;
}

// distributions.c random_standard_exponential + standard_exponential_unlikely
double GeneratorNp::random_standard_exponential_() {
    for (;;) {
        uint64_t ri = bg_.next_uint64();
        ri >>= 3;                      // 61 bit
        const unsigned idx = (unsigned)(ri & 0xFF);
        ri >>= 8;                      // 53 bit
        const double x = (double)ri * we_double[idx];
        if (ri < ke_double[idx]) return x;  // 快路径 ~98.9%
        if (idx == 0) {
            // 尾部：ziggurat_exp_r - log1p(-U)
            return ziggurat_exp_r - std::log1p(-bg_.next_double());
        } else if ((fe_double[idx - 1] - fe_double[idx]) * bg_.next_double() +
                       fe_double[idx] <
                   std::exp(-x)) {
            return x;
        }
        // 拒绝 → 整体重抽
    }
}

std::vector<double> GeneratorNp::exponential(double scale, size_t n) {
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = scale * random_standard_exponential_();
    return out;
}

// distributions.c random_standard_normal
double GeneratorNp::random_standard_normal_() {
    for (;;) {
        uint64_t r = bg_.next_uint64();
        const unsigned idx = (unsigned)(r & 0xff);
        r >>= 8;                                    // 56 bit
        const int sign = (int)(r & 0x1);
        const uint64_t rabs = (r >> 1) & 0x000fffffffffffffULL;  // 52 bit
        double x = (double)rabs * wi_double[idx];
        if (sign & 0x1) x = -x;
        if (rabs < ki_double[idx]) return x;        // 快路径 ~99.3%
        if (idx == 0) {
            for (;;) {                              // 尾部
                const double xx = -ziggurat_nor_inv_r * std::log1p(-bg_.next_double());
                const double yy = -std::log1p(-bg_.next_double());
                if (yy + yy > xx * xx)
                    return ((rabs >> 8) & 0x1) ? -(ziggurat_nor_r + xx)
                                               : ziggurat_nor_r + xx;
            }
        } else {
            if (((fi_double[idx - 1] - fi_double[idx]) * bg_.next_double() +
                 fi_double[idx]) < std::exp(-0.5 * x * x))
                return x;
        }
    }
}

std::vector<double> GeneratorNp::standard_normal(size_t n) {
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = random_standard_normal_();
    return out;
}

// distributions.c random_standard_gamma（alpha==1 走 standard_exponential 捷径）
double GeneratorNp::random_standard_gamma_(double shape) {
    if (shape == 1.0) return random_standard_exponential_();
    if (shape == 0.0) return 0.0;
    if (shape < 1.0) {
        for (;;) {
            const double U = bg_.next_double();
            const double V = random_standard_exponential_();
            if (U <= 1.0 - shape) {
                const double X = std::pow(U, 1. / shape);
                if (X <= V) return X;
            } else {
                const double Y = -std::log((1 - U) / shape);
                const double X = std::pow(1.0 - shape + shape * Y, 1. / shape);
                if (X <= (V + Y)) return X;
            }
        }
    }
    const double b = shape - 1. / 3.;
    const double c = 1. / std::sqrt(9. * b);
    for (;;) {
        double X, V;
        do {
            X = random_standard_normal_();
            V = 1.0 + c * X;
        } while (V <= 0.0);
        V = V * V * V;
        const double U = bg_.next_double();
        if (U < 1.0 - 0.0331 * (X * X) * (X * X)) return (b * V);
        if (std::log(U) < 0.5 * X * X + b * (1. - V + std::log(V))) return (b * V);
    }
}

// _generator.pyx dirichlet 标准分支（alpha.max() >= 0.1）：
//   acc 顺序累加；invacc = 1./acc；val * invacc（乘倒数，非除法）
std::vector<double> GeneratorNp::dirichlet_ones(size_t d) {
    std::vector<double> out(d, 0.0);
    double acc = 0.;
    for (size_t j = 0; j < d; j++) {
        out[j] = random_standard_gamma_(1.0);
        acc = acc + out[j];
    }
    const double invacc = 1. / acc;
    for (size_t j = 0; j < d; j++) out[j] = out[j] * invacc;
    return out;
}

// _generator.pyx _shuffle_int：for i in reversed(range(first, n))：
//   j = random_bounded_uint64(bitgen, 0, i, 0, 0); swap(data[i], data[j])
void GeneratorNp::shuffle_int_(int64_t n, int64_t first, int64_t* data) {
    for (int64_t i = n - 1; i >= first; i--) {
        const uint64_t j = bg_.random_bounded_uint64(0, (uint64_t)i, 0, false);
        const int64_t tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }
}

// _generator.pyx choice(replace=False, p=None, shuffle=True)：
//   pop>10000 且 size>pop//50 → 尾部洗牌；否则 Floyd + 线性探测哈希集合
std::vector<int64_t> GeneratorNp::choice_no_replace(int64_t pop_size,
                                                    int64_t size) {
    std::vector<int64_t> idx((size_t)size);
    const int64_t cutoff = 50;  // shuffle=True
    if (pop_size > 10000 && (size > (pop_size / cutoff))) {
        std::vector<int64_t> arr((size_t)pop_size);
        for (int64_t i = 0; i < pop_size; i++) arr[(size_t)i] = i;  // arange
        const int64_t first = std::max(pop_size - size, (int64_t)1);
        shuffle_int_(pop_size, first, arr.data());
        std::memcpy(idx.data(), arr.data() + (pop_size - size),
                    (size_t)size * sizeof(int64_t));
        return idx;
    }
    // Floyd's algorithm
    uint64_t set_size = (uint64_t)(1.2 * (double)size);
    const uint64_t mask = gen_mask(set_size);
    set_size = 1 + mask;
    std::vector<uint64_t> hash_set((size_t)set_size, ~(uint64_t)0);
    for (int64_t j = pop_size - size; j < pop_size; j++) {
        const uint64_t val = bg_.random_bounded_uint64(0, (uint64_t)j, 0, false);
        uint64_t loc = val & mask;
        while (hash_set[(size_t)loc] != ~(uint64_t)0 &&
               hash_set[(size_t)loc] != val)
            loc = (loc + 1) & mask;
        if (hash_set[(size_t)loc] == ~(uint64_t)0) {
            hash_set[(size_t)loc] = val;
            idx[(size_t)(j - (pop_size - size))] = (int64_t)val;
        } else {  // val 已在集合 → 改插 j
            loc = (uint64_t)j & mask;
            while (hash_set[(size_t)loc] != ~(uint64_t)0) loc = (loc + 1) & mask;
            hash_set[(size_t)loc] = (uint64_t)j;
            idx[(size_t)(j - (pop_size - size))] = j;
        }
    }
    shuffle_int_(size, 1, idx.data());  // if shuffle: _shuffle_int(size, 1)
    return idx;
}

// _generator.pyx choice(replace=True, p=None) → integers(0, pop, size)
// _bounded_integers.pyx _rand_int64：rng = high-1-low（闭区间上界）
std::vector<int64_t> GeneratorNp::choice_replace(int64_t pop_size,
                                                 int64_t size) {
    std::vector<int64_t> idx((size_t)size);
    std::vector<uint64_t> out((size_t)size);
    bg_.random_bounded_uint64_fill(0, (uint64_t)(pop_size - 1), (size_t)size,
                                   false, out.data());
    for (size_t i = 0; i < (size_t)size; i++) idx[i] = (int64_t)out[i];
    return idx;
}
