// Plain forced-gap baseline. Filler answers are observed but never learned from.
// A physical question at t may not repeat any of the previous g predicates.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "rng_np.hpp"

struct P4GapQuery {
    std::vector<double> w, normal;
    double b = 0;
    int64_t pa = -1, pb = -1;
};

inline P4GapQuery p4_gap_query(const std::vector<double>& w, double b,
                              int64_t pa, int64_t pb) {
    P4GapQuery q{w, w, b, pa, pb};
    // On sum(u)=1, w.u-b = (w-b*1).u. Compare the full initial simplex,
    // not a changing posterior region. Sign/scale do not distinguish repeats.
    double scale = 0;
    for (double& x : q.normal) { x -= b; scale = std::max(scale, std::abs(x)); }
    if (!(scale > 0) || !std::isfinite(scale))
        throw std::invalid_argument("zero/nonfinite comparison predicate");
    for (double& x : q.normal) x /= scale;
    return q;
}

inline bool p4_gap_same(const P4GapQuery& a, const P4GapQuery& b) {
    if (a.normal.size() != b.normal.size()) return false;
    double same = 0, flipped = 0;
    for (size_t j = 0; j < a.normal.size(); ++j) {
        same = std::max(same, std::abs(a.normal[j] - b.normal[j]));
        flipped = std::max(flipped, std::abs(a.normal[j] + b.normal[j]));
    }
    // Conservative float32 tolerance: also block nearly parallel predicates.
    // This is a symmetric pairwise test, not a transitive clustering relation.
    return std::min(same, flipped) <= 1e-6;
}

inline std::vector<P4GapQuery> p4_gap_catalogue(const float* C, int64_t k, int64_t d,
                                              size_t target) {
    std::vector<P4GapQuery> pool;
    for (int64_t a = 0; a < k; ++a) {
        for (int64_t b = a + 1; b < k; ++b) {
            std::vector<double> w((size_t)d);
            for (int64_t j = 0; j < d; ++j)
                w[(size_t)j] = (double)C[a*d+j] - (double)C[b*d+j];
            // A filler must have both possible answers on the initial simplex.
            auto mm = std::minmax_element(w.begin(), w.end());
            if (!(*mm.first < 0 && *mm.second > 0)) continue;
            auto q = p4_gap_query(w, 0, a, b);
            bool duplicate = false;
            for (const auto& old : pool) if (p4_gap_same(q, old)) { duplicate = true; break; }
            if (!duplicate) pool.push_back(std::move(q));
            if (pool.size() >= target) return pool;
        }
    }
    return pool;
}

class P4VoteGap {
    int64_t gap_, trial_, block_ = -1;
    double theta_;
    const std::vector<P4GapQuery>& pool_;
    const std::vector<double>& utility_;
    GeneratorNp filler_rng_;
    FILE* trace_;
    P4GapQuery core_;
    std::vector<P4GapQuery> history_;
    std::vector<bool> used_;
    size_t cursor_ = 0;

    bool eligible(const P4GapQuery& q) const {
        const size_t start = history_.size() > (size_t)gap_ ? history_.size() - gap_ : 0;
        for (size_t i = start; i < history_.size(); ++i)
            if (p4_gap_same(q, history_[i])) return false;
        return true;
    }
    void emit(const P4GapQuery& q, bool filler, bool plus) {
        if (!eligible(q)) throw std::logic_error("semantic gap violation");
        for (size_t j = history_.size(); j > 0; --j) {
            if (!p4_gap_same(q, history_[j-1])) continue;
            int64_t observed = (int64_t)(history_.size() - j);
            if (min_observed_gap < 0 || observed < min_observed_gap) min_observed_gap = observed;
            break;
        }
        if (trace_) {
            fprintf(trace_, "%lld,%.17g,%zu,%s,%lld,%lld,%lld,%d,%.17g",
                    (long long)trial_, theta_, history_.size()+1, filler ? "filler" : "core",
                    (long long)block_, (long long)q.pa, (long long)q.pb, plus ? 1 : 0, q.b);
            for (double x : q.w) fprintf(trace_, ",%.17g", x);
            fprintf(trace_, "\n");
        }
        history_.push_back(q);
        if (filler) ++filler_votes; else ++core_votes;
    }
public:
    int64_t core_votes = 0, filler_votes = 0, min_observed_gap = -1;
    P4VoteGap(int64_t gap, int64_t trial, double theta,
              const std::vector<P4GapQuery>& pool, const std::vector<double>& utility,
              uint64_t seed, uint64_t tag, FILE* trace = nullptr)
        : gap_(gap), trial_(trial), theta_(theta), pool_(pool), utility_(utility),
          filler_rng_({seed, 0x474150, (uint64_t)trial, (uint64_t)(int64_t)(theta*100), tag}),
          trace_(trace), used_(pool.size(), false) {
        if (gap < 0) throw std::invalid_argument("min-gap must be nonnegative");
    }
    void set_core(const std::vector<double>& w, double b, int64_t pa, int64_t pb, int64_t block) {
        if (pa < 0 || pb < 0) throw std::runtime_error("gap baseline requires real data point pairs");
        core_ = p4_gap_query(w, b, pa, pb); block_ = block;
    }
    void before_core_vote() {
        while (!eligible(core_)) {
            size_t pick = pool_.size();
            // Prefer previously unused fillers; then cycle over eligible fillers.
            // Only the pending question and past interactions are consulted.
            for (int pass = 0; pass < 2 && pick == pool_.size(); ++pass) {
                for (size_t i = 0; i < pool_.size(); ++i) {
                    size_t j = (cursor_ + i) % pool_.size();
                    if (pass == 0 && used_[j]) continue;
                    if (!p4_gap_same(pool_[j], core_) && eligible(pool_[j])) { pick = j; break; }
                }
            }
            if (pick == pool_.size())
                throw std::runtime_error("no eligible real filler: requested gap is infeasible for this catalogue");
            const auto& q = pool_[pick];
            double value = 0;
            for (size_t j = 0; j < q.w.size(); ++j) value += q.w[j] * utility_[j];
            bool plus = value >= q.b;
            if (theta_ != 0 && filler_rng_.random() >= 1-theta_) plus = !plus;
            emit(q, true, plus); used_[pick] = true; cursor_ = (pick+1) % pool_.size();
        }
    }
    void after_core_vote(bool plus) { emit(core_, false, plus); }
};
