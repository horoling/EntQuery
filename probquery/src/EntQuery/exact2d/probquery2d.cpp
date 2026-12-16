// ProbQuery in two dimensions with exact probabilities (2026-12-10). C++ port of
// scripts/run_2d_exact.py (random error) and scripts/run_2d_noerror.py (no error).
//
//   probquery2d <candidates> <users> <flips|-> <theta> <delta> <cap>
//
// candidates: first line "n 2", then the n candidates from left to right (results/final_20261121/cohort2d/<name>_C.txt)
// users:      one v per line (utility vector (v, 1-v))
// flips:      one line per user, cap characters 0/1 (1 = this answer is flipped); "-" when theta = 0
// theta = 0:  no error. Score = expected number of eliminated candidates s*(m-a)+(1-s)*a. Return when one is left.
// theta > 0:  random error. Score = S(q) = 2(1-2theta)s(1-s), i.e. the boundary maximising s(1-s).
//             Update: answered side * (1-theta), other side * theta. Return when max P >= 1-delta. No guard.
// Ties: leftmost boundary. All neighbouring boundaries are questions.
// Output, one line per user: returned (index in the candidate list, -1 = not returned) Q nanoseconds, then for
// each question "b a" (boundary between candidates b and b+1; a = 1 if the answer was "left").
// nanoseconds = time to choose the question and update, summed over the user's questions (steady_clock).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 7) { std::fprintf(stderr, "usage: probquery2d candidates users flips theta delta cap\n"); return 2; }
    std::ifstream fc(argv[1]), fu(argv[2]);
    const std::string flips_path = argv[3];
    const double theta = std::atof(argv[4]), delta = std::atof(argv[5]);
    const int cap = std::atoi(argv[6]);
    int n, d;
    if (!(fc >> n >> d) || d != 2 || n < 1) { std::fprintf(stderr, "bad candidates file\n"); return 2; }
    std::vector<double> m(n), c(n);
    for (int i = 0; i < n; ++i) { double x1, x2; fc >> x1 >> x2; m[i] = x1 - x2; c[i] = x2; }
    std::vector<double> cuts(n > 1 ? n - 1 : 0), prior(n);
    for (int k = 0; k + 1 < n; ++k) cuts[k] = (c[k] - c[k + 1]) / (m[k + 1] - m[k]);
    for (int k = 0; k < n; ++k) prior[k] = (k + 1 < n ? cuts[k] : 1.0) - (k > 0 ? cuts[k - 1] : 0.0);
    std::vector<double> users; { double v; while (fu >> v) users.push_back(v); }
    std::vector<std::string> flips;
    if (theta > 0) { std::ifstream ff(flips_path); std::string s; while (ff >> s) flips.push_back(s); }
    std::vector<double> w(n), s(n);
    for (size_t t = 0; t < users.size(); ++t) {
        const double v = users[t];
        std::vector<int> qb, qa;
        long long ns = 0;
        int returned = -1;
        if (theta == 0) {
            int lo = 0, hi = n - 1;
            while (lo < hi) {
                auto t0 = std::chrono::steady_clock::now();
                double total = 0;
                for (int k = lo; k <= hi; ++k) total += prior[k];
                const int mm = hi - lo + 1;
                double acc = 0, best = -1; int b = lo;
                for (int k = lo; k < hi; ++k) {
                    acc += prior[k] / total;
                    const int a = k - lo + 1;
                    const double e = acc * (mm - a) + (1 - acc) * a;
                    if (e > best) { best = e; b = k; }
                }
                const bool left = v < cuts[b];
                ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                qb.push_back(b); qa.push_back(left);
                if (left) hi = b; else lo = b + 1;
            }
            returned = lo;
        } else {
            for (int k = 0; k < n; ++k) w[k] = prior[k];
            while (true) {
                double total = 0; for (int k = 0; k < n; ++k) total += w[k];
                int top = 0; for (int k = 1; k < n; ++k) if (w[k] > w[top]) top = k;
                if (w[top] / total >= 1 - delta) { returned = top; break; }
                if ((int)qb.size() >= cap || n == 1) break;
                auto t0 = std::chrono::steady_clock::now();
                double acc = 0, best = -1; int b = 0;
                for (int k = 0; k + 1 < n; ++k) {
                    acc += w[k] / total;
                    const double e = acc * (1 - acc);
                    if (e > best) { best = e; b = k; }
                }
                const bool truth_left = v < cuts[b];
                const bool flipped = flips[t][qb.size()] == '1';
                const bool left = truth_left != flipped;
                for (int k = 0; k < n; ++k) w[k] *= ((k <= b) == left) ? 1 - theta : theta;
                ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                qb.push_back(b); qa.push_back(left);
            }
        }
        std::printf("%d %zu %lld", returned, qb.size(), ns);
        for (size_t i = 0; i < qb.size(); ++i) std::printf(" %d %d", qb[i], qa[i]);
        std::printf("\n");
    }
    return 0;
}
