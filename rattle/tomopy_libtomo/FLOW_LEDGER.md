# Rattle DSP Flow Ledger — `tomopy_libtomo`

- **Upstream repo:** `https://github.com/tomopy/tomopy` (`source/libtomo/recon/`, BSD-3-Clause)
- **Upstream commit SHA:** `d96d857e37bcbd94b20db5b99a1c47275db83fbd`
- **Contract:** **Regime B** (`0 ULP` bit-exact IEEE-754 binary32 parity vs `gcc -std=c11 -O2 -fno-fast-math -ffp-contract=off -lm`).

## Stage 1 — Oracle Freeze (`dsp_flow/tomopy_libtomo/oracle/`)
- Driver: `dsp_flow/tomopy_libtomo/oracle/gen_oracle.c`
- 11 deterministic SHA-256 fixtures (4 inputs, 7 goldens) verified `0` diff bytes across 2 runs and `sha256sum -c sha256sums.txt` OK.

## Stage 2 — GEDK Pure-Rust Port & Baseline (`dsp_flow/tomopy_libtomo/gedk_app/`)
- Standalone offline crate `tomopy_libtomo_gedk` pinning only `gedk` (`default-features = false`), zero crates.io dependencies.
- `cargo test --offline --release -- --nocapture`: `3 passed; 0 failed` (`0` warnings in `tomopy_libtomo_gedk`, `0 ULP`, `0` NaN/Inf across all 7 goldens).
- Untouched baseline snapshot saved at `dsp_flow/tomopy_libtomo/gedk_app/orig_snapshot/dsp.rs`.
- Pinned CPU-0 (`taskset -c 0`) baseline floor (`bench_tomopy`):
  - `project_1x128x128_90a`: median `14,730.09 us`
  - `fbp_1x128x128_90a`: median `15,588.53 us`
  - `art2_1x128x128_90a`: median `34,387.57 us`
  - `end_to_end_sum`: median `64,706.19 us`

## Stages 3–6 — Proved Rattle Kernels, Optimization, FFI Wiring & Pure-Rust Backport
- **Proved Rattle Crates (`prototypes/tomopy_libtomo/`, `#![total]`, `proved = True`, `0` axioms / `0` forbidden tokens, `0` `dup_scan.py` hits):**
  - `//tomopy_libtomo/base:tomopy_libtomo_base` (`tomopy_libtomo_base_test`): exact Regime B IEEE-754 binary32 specs (`ray_coord32`, `seg_dist32`, `mid_grid32`, `ray_mac32`) and whole-volume `project_base`, `fbp_base`, `art_base`.
  - `//tomopy_libtomo/opt:tomopy_libtomo_opt` (`tomopy_libtomo_opt_test`): proved 8-lane AVX2 `f32x8` lane equivalence (`ray_coord_f32x8`, `seg_dist_f32x8`, `mid_grid_f32x8`), fused AVX2 `calc_and_trim_coords_opt` (`vmovmskps` 8-lane skip & bulk store), pure 256-bit AVX2 `calc_dist_opt` (`vsqrtps`/`vroundps`/magic-bias `vpaddd`/`vpmulld`), zero-`simdata` `art_opt` with flat ray-geometry cache (`0` `ud2` in hot kernels, `379` `%ymm` instructions).
  - `//tomopy_libtomo:tomopy_libtomo_bridge` + `libtomopy_libtomo_rattle.so` (`rattle_join(o3 = True, whole_program = True)`, `-fuse-ld=bfd`, explicit `(ptr, len)` C ABI).
- **Planted-Bug Rejections:** `base::seg_dist_scalar` (`mul32(dx, dx) -> mul32(dx, dy)`) and `opt::ray_coord_f32x8` (`grid_val - src_a -> grid_val + src_a`) both rejected by `bazel build` and cleanly restored.
- **Stage 5 & 6 Parity & Backport (`dsp_flow/tomopy_libtomo/gedk_app/`):**
  - `TOMOPY_RATTLE=rust|base|all|opt|project|fbp|art` verified at exact `0 ULP` (`0` mismatches, `0` NaN/Inf) across all 7 frozen goldens (`3/3` tests pass, `0` warnings in `tomopy_libtomo_gedk`).
  - Bucket-A pure-Rust backport: reusable thread-local scratch, hoisted angle/detector tables, fused AVX2 `calc_and_trim_coords` & `calc_dist`, early `< 2` ray skip, zero-`simdata` `art` with flat ray-geometry cache.
- **15-Round Pinned CPU-0 3-Way Benchmark (`dsp_flow/tomopy_libtomo/bench/{run_3way.py,timings.csv,run.json}`, seed `20261221`):**
  - `project_1x128x128_90a`: `8,498.03` → `3,645.67` (**`2.33×`**) → `4,248.94` µs (**`2.00×`**, `87.6%` capture)
  - `fbp_1x128x128_90a`: `9,032.41` → `3,279.29` (**`2.75×`**) → `4,183.48` µs (**`2.16×`**, `84.3%` capture)
  - `art2_1x128x128_90a`: `21,002.02` → `6,109.11` (**`3.44×`**) → `7,194.55` µs (**`2.92×`**, `92.7%` capture)
  - **`end_to_end_sum`**: `38,481.97` → `13,004.03` (**`2.96×`**) → `15,663.22` µs (**`2.46×`**, `89.6%` capture)
  - Remaining 10.4% Bucket-B gap: proof-discharged bounds-check elision (`0 ud2` without `unsafe get_unchecked`) + `rattle_join(o3 = True, whole_program = True)` codegen.
- **Verification Gate:** `./dsp_flow/tomopy_libtomo/check` → exit `0` (`ALL TOMOPY_LIBTOMO CHECKS PASSED`).
