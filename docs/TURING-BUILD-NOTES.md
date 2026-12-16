# Turing build notes (sm_75: Quadro RTX 6000 / RTX 2xxx)

This branch = our main Strata build (7db50583b, engine 0.1.77.99, built for
sm_89) with the two q4_lite prefill modifications for Turing (sm_75) stacked
on top as a single commit. The patched files are byte-identical between this
main build and the q4_lite 0.1.77 base, so both changes apply cleanly.

## What changed (squashed from q4lite-0.1.77-kqd-r1-gdn)

### 1. kqd fused prefill for Qwen4 UD-Q4_K_XL (source 73c4ef0, branch q4lite-0.1.77-kqd)
- File: engine/src/prefill/moe_fused_iq.cu
- On sm_75 the fused expert path set up the K-quant gate/up and Q5_1/Q8_0
  downs but never d.kqd, so Qwen4 UD-Q4_K_XL's Q4_K/Q5_K gate-up with a
  Q5_K/Q6_K down fell back to the int8 dp4a kernels.
- Fix: set up the two 128-row (WW 2) down instances in the Turing branch and
  set d.kqd/occ_kqd5/6, gated by STRATA_PF_FUSED_KQD (as on sm_80+); let the
  kKqDownGeo condition take the pair on Turing when d.kqd is set; extend
  t75_pair_ok so experts_native's Turing missing-instance guard accepts the
  same pair instead of exit(1).

### 2. GDN tensor-core path for sm_75 (source 6deae40, branch q4lite-0.1.77-kqd-r1-gdn)
- Files: engine/src/prefill/gdn_tc.cuh (+223), engine/src/prefill/kernels.cu (+57),
  engine/tests/gdn_tc_sm75_check.cu (new, +292)
- Env gates: STRATA_GDN_TC=1, STRATA_GDN_TC75=1
- Built from /root/build/strata-q077-gdn on 2026-12-12 (base 84b1e8307 +
  qwen4-kqd r1 patch 9c1e3f71, written via OpenCode/DeepSeek).
- Deployment: installed as Strata component 0.1.79.1 on 2026-12-13 on both
  Quadro RTX 6000 Qwen4 servers (:8081/:8082) so it outranks stock q4_lite
  0.1.79 (stock measured ~18% slower prefill on Turing).

## Measured (Quadro RTX 6000, Qwen4-35B-A3B UD-Q4_K_XL)

| metric        | stock Strata | this Turing build |
|---------------|--------------|-------------------|
| decode        | ~100 t/s     | ~115-125 t/s      |
| prefill 80k   | ~2000 t/s    | ~2600 t/s         |

~20-40% prefill increase on Turing 2xxx and Quadros.

## Build notes
- nvcc -arch=sm_75 for the Quadros (sm_89 for Huihui). The build trees used
  on CT102: /root/build/strata-q077-gdn (build-sm75, build-gdn75,
  build-q4lite-cuda13).
- sm_75 context: no BF16 MMA; 122 KB smem needs sm_80+. The gdn_chunk kkt
  invalid-argument issue on sm_75 has the env workaround STRATA_Q4_NO_CHUNK=1
  (or --chunk 32) in the 0.1.77 generation.
- Upstream drift caveat: current upstream main (0.1.82 generation) rewrote
  all three patched files (~1000-line drift since 84b1e8307, notably
  moe_fused_iq.cu). Porting these changes onto upstream main needs manual
  work; this branch targets our 0.1.77-generation main build.

Original patch authorship: Claude (CT102 builds); GDN work via
OpenCode/DeepSeek. Squashed, documented and committed by Mk1, 2026-12-16.
