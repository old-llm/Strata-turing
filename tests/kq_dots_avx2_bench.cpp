// kq_dots_avx2_bench: microbenchmark of the patched q4k_dot against the frozen shipped one (tests/kq_dots_avx2_ref.hpp).
// Indicative only on CT103 (Ryzen 7 5825U, Zen 3); production is an EPYC 7352 (Zen 2).  Run pinned with taskset, e.g.
//   taskset -c 0 ./kq_dots_avx2_bench 21 200000
#include "kq_dots_avx2_ref.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace kq = strata::kernels::cpu::kqd;

static void fill(uint8_t* p, size_t n, std::mt19937_64& rng) { for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)rng(); }

int main(int argc, char** argv) {
    const int runs = argc > 1 ? std::atoi(argv[1]) : 21;
    const long reps = argc > 2 ? std::atol(argv[2]) : 200000;
    std::mt19937_64 rng(1234567);
    const int nbs[] = {10, 20};
    const int nts[] = {1, 8};
    volatile float sink = 0.f;
    for (int nb : nbs) {
        std::vector<uint8_t> w((size_t)nb * 144);
        fill(w.data(), w.size(), rng);
        for (int nt : nts) {
            std::vector<std::vector<uint8_t>> acts(nt, std::vector<uint8_t>((size_t)nb * 292));
            std::vector<const void*> ap(nt);
            for (int t = 0; t < nt; ++t) { fill(acts[t].data(), acts[t].size(), rng); ap[t] = acts[t].data(); }
            std::vector<float> res(nt);
            ref::q4k_dot_ref((const block_q4_K*)w.data(), nb, ap.data(), nt, res.data());
            for (int t = 0; t < nt; ++t) sink += res[t];
            std::vector<double> so, sn;
            for (int r = 0; r < runs; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                for (long k = 0; k < reps; ++k) { ref::q4k_dot_ref((const block_q4_K*)w.data(), nb, ap.data(), nt, res.data()); sink += res[k % nt]; }
                auto t1 = std::chrono::steady_clock::now();
                so.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)reps);
                t0 = std::chrono::steady_clock::now();
                for (long k = 0; k < reps; ++k) { kq::q4k_dot((const block_q4_K*)w.data(), nb, ap.data(), nt, res.data()); sink += res[k % nt]; }
                t1 = std::chrono::steady_clock::now();
                sn.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)reps);
            }
            std::sort(so.begin(), so.end());
            std::sort(sn.begin(), sn.end());
            const double mo = so[runs / 2], mn = sn[runs / 2];
            std::printf("nb=%2d nt=%d  shipped %9.1f ns   patched %9.1f ns   speedup %.3fx  (%+.1f%%)\n", nb, nt, mo, mn, mo / mn, 100.0 * (mo - mn) / mo);
        }
    }
    if (sink == -1.f) std::printf("sink\n");
    return 0;
}
