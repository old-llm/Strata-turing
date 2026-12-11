// kq_dots_avx2_check: bit-exactness of the patched multi-token Q4_K dot (kq::q4k_dot) against a frozen copy of the
// shipped (engine 0.1.73, 5fc48465d) multi-token kernel (ref::q4k_dot_ref).  Every float result is compared with
// memcmp, token by token, over random and edge-case Q4_K blocks, token counts nt = 1..8 (plus odd tails), and
// block counts nb = 0, 1, 2, 3, odd and large.  Build and run commands are in NOTES.md.
#include "kernels/cpu/kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace kq = strata::kernels::cpu::kqd;

#include "kq_dots_avx2_ref.hpp"


namespace {
inline void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v & 255); p[1] = (uint8_t)(v >> 8); }

// finite IEEE-754 binary16 bit patterns (no Inf/NaN): sign, exponent 0..30, mantissa
uint16_t rand_half_finite(std::mt19937_64& rng) {
    static const uint16_t fixed[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7bfe, 0x0002, 0x3555};
    if ((rng() % 8) == 0) return fixed[rng() % (sizeof(fixed) / sizeof(fixed[0]))];
    const uint16_t sign = (uint16_t)((rng() & 1) << 15);
    const uint16_t exp = (uint16_t)(rng() % 31);           // 0..30: subnormal..max finite
    const uint16_t man = (uint16_t)(rng() & 0x3ff);
    return (uint16_t)(sign | (exp << 10) | man);
}

float rand_float_finite(std::mt19937_64& rng) {
    static const float fixed[] = {0.f, -0.f, 1.f, -1.f, 1e-30f, -1e-30f, 1e30f, -1e30f, 0.5f, -0.5f};
    if ((rng() % 8) == 0) return fixed[rng() % (sizeof(fixed) / sizeof(fixed[0]))];
    const float m = 0.5f + (float)(rng() % 1000000) / 1000000.f;
    const int e = (int)(rng() % 40) - 20;
    return std::ldexp(m, e) * ((rng() & 1) ? 1.f : -1.f);
}

// fill one Q4_K weight block; mode selects edge qs patterns
void make_wblock(uint8_t* b, std::mt19937_64& rng, int mode) {
    std::memset(b, 0, 144);
    put16(b + 0, rand_half_finite(rng));       // d
    put16(b + 2, rand_half_finite(rng));       // dmin (may be negative)
    for (int k = 4; k < 16; ++k) b[k] = (uint8_t)rng();   // scale/min bytes (all 6-bit fields)
    if ((rng() % 4) == 0) { const uint8_t fill = (rng() & 1) ? 0x00 : 0xff; for (int k = 4; k < 16; ++k) b[k] = fill; }  // scales 0 / 63
    uint8_t* qs = b + 16;
    switch (mode) {
        case 0: for (int k = 0; k < 128; ++k) qs[k] = (uint8_t)rng(); break;
        case 1: for (int k = 0; k < 128; ++k) qs[k] = 0x00; break;
        case 2: for (int k = 0; k < 128; ++k) qs[k] = 0xff; break;
        case 3: for (int k = 0; k < 128; ++k) qs[k] = 0x55; break;
        default: for (int k = 0; k < 128; ++k) qs[k] = 0xaa; break;
    }
}

// fill one Q8_K activation block; bsums either the true pair sums (mode even) or saturated extremes
void make_ablock(uint8_t* b, std::mt19937_64& rng, int mode) {
    std::memset(b, 0, 292);
    const float d = rand_float_finite(rng);
    std::memcpy(b, &d, 4);
    int8_t* q = (int8_t*)(b + 4);
    for (int k = 0; k < 256; ++k) {
        if (mode == 0) q[k] = (int8_t)rng();
        else if (mode == 1) q[k] = (int8_t)0x80;
        else if (mode == 2) q[k] = (int8_t)0x7f;
        else q[k] = (int8_t)((rng() & 1) ? 0x7f : 0);
    }
    for (int j = 0; j < 16; ++j) {
        int16_t s;
        if (mode == 3) {
            s = (int16_t)((rng() & 1) ? 0x7fff : (int16_t)0x8000);
        } else {
            s = 0;
            for (int k = 0; k < 16; ++k) s = (int16_t)(s + (int16_t)q[16 * j + k]);
        }
        std::memcpy(b + 260 + 2 * j, &s, 2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const long iters = argc > 1 ? std::atol(argv[1]) : 20000;
    std::mt19937_64 rng(0x5fca11ULL);
    long blocks = 0, token_results = 0, mismatches = 0, calls = 0;
    long nt_count[9] = {0}, nb_odd = 0, edge_specials = 0;
    const int nts[] = {1, 2, 3, 4, 5, 6, 7, 8};
    const int nbs[] = {0, 1, 2, 3, 4, 7, 10, 12, 13, 17, 20, 31};
    for (long it = 0; it < iters; ++it) {
        const int nt = nts[rng() % 8];
        const int nb = nbs[rng() % (sizeof(nbs) / sizeof(nbs[0]))];
        const int wmode = (int)(rng() % 5), amode = (int)(rng() % 4);
        std::vector<uint8_t> w((size_t)nb * 144);
        for (int b = 0; b < nb; ++b) make_wblock(&w[(size_t)b * 144], rng, wmode);
        std::vector<std::vector<uint8_t>> acts(nt, std::vector<uint8_t>((size_t)nb * 292));
        std::vector<const void*> ap(nt);
        for (int t = 0; t < nt; ++t) {
            for (int b = 0; b < nb; ++b) make_ablock(&acts[t][(size_t)b * 292], rng, amode);
            ap[t] = acts[t].empty() ? nullptr : acts[t].data();
        }
        // canaries after res to catch a write past nt
        std::vector<float> rnew(nt + 4, 12345.5f), rold(nt + 4, 12345.5f);
        kq::q4k_dot((const block_q4_K*)w.data(), nb, ap.data(), nt, rnew.data());
        ref::q4k_dot_ref((const block_q4_K*)w.data(), nb, ap.data(), nt, rold.data());
        ++calls;
        blocks += nb;
        nt_count[nt]++;
        if (nb & 1) ++nb_odd;
        if (wmode != 0) ++edge_specials;
        for (int t = 0; t < nt; ++t) {
            ++token_results;
            if (std::memcmp(&rnew[t], &rold[t], 4) != 0) {
                if (++mismatches <= 10) {
                    uint32_t a, b; std::memcpy(&a, &rnew[t], 4); std::memcpy(&b, &rold[t], 4);
                    std::printf("MISMATCH it=%ld nt=%d nb=%d token=%d new=%08x(%g) ref=%08x(%g)\n", it, nt, nb, t, a, rnew[t], b, rold[t]);
                }
            }
        }
        for (int k = nt; k < nt + 4; ++k) {
            if (rnew[k] != 12345.5f || rold[k] != 12345.5f) {
                std::printf("CANARY overwritten it=%ld nt=%d k=%d new=%g ref=%g\n", it, nt, k, rnew[k], rold[k]);
                ++mismatches;
            }
        }
    }
    std::printf("calls=%ld weight_blocks=%ld token_results=%ld mismatches=%ld nb_odd_calls=%ld qs_edge_calls=%ld\n", calls, blocks, token_results, mismatches, nb_odd, edge_specials);
    std::printf("calls per nt:");
    for (int t = 1; t <= 8; ++t) std::printf(" nt%d=%ld", t, nt_count[t]);
    std::printf("\n");
    std::printf("%s\n", mismatches == 0 ? "PASSED" : "FAILED");
    return mismatches == 0 ? 0 : 1;
}
