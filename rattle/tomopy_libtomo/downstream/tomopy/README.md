# Downstream Demo: `tomopy_libtomo` → TomoPy

**Headline:** Swapping only `libtomo-recon.so` inside unmodified [TomoPy](https://github.com/tomopy/tomopy) (`d96d857e`) accelerates CPU CT reconstruction by **`3.91×` on FBP**, **`3.38×` on 256² ART**, **`2.65×` on 128² ART**, and **`1.77×` on Radon forward projection** using our formally proved 0-axiom Rattle AVX2 kernels (**`3.26×` / `3.16×` / `2.40×` / `1.59×`** via the zero-Rattle pure-Rust backport) — with **exact `0 ULP` (`0.00e+00`, `0` diff bytes) IEEE-754 binary32 parity** against stock GCC `-O3` TomoPy and **`18/18` upstream CPU `pytest` tests passing**.

## 1. Injection & Isolation

TomoPy loads `libtomo-recon.so` dynamically via `ctypes.util.find_library("tomo-recon")` (`tomopy/util/extern/__init__.py:55`). Zero Python files in TomoPy were modified. All three arms run in the same Python 3.12 environment against identical CMake Release builds (`-O3 -DNDEBUG -std=gnu11 -fPIC -fopenmp-simd`, `TOMOPY_USE_ARCH=OFF`, matching conda-forge CPU packages), swapping only `LD_LIBRARY_PATH`:

| Arm | `libtomo-recon.so` Implementation | Replaced Symbols | Dispatch & Thread Safety |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `tomopy/tomopy@d96d857e` Release build | None | Stock scalar C |
| **Arm B1 (Rattle Opt)** | `adapter_rattle.c` → proved `libtomopy_libtomo_rattle.so` (`0` axioms, `0` `ud2`) | `project`, `fbp`, `art` only | `__builtin_cpu_supports("avx2")` + stock fallback; `_Thread_local` scratch |
| **Arm B2 (Backport)** | `adapter_backport.c` → pure-Rust `tomopy_libtomo_gedk` staticlib (zero Rattle dep) | `project`, `fbp`, `art` only | `is_x86_feature_detected!("avx2")` + stock fallback; `thread_local!` scratch |

All untouched `libtomo-recon.so` exports (`bart`, `osem`, `ospml_hybrid`, `ospml_quad`, `tikh`, `tv`, `grad`, `vector*`, `project2`, `project3`) and sibling libraries (`libtomo-gridrec.so`, `libtomo-misc.so`, `libtomo-prep.so`) are compiled from identical unmodified upstream objects. Every worker process verifies `/proc/self/maps` and `tomopy_demo_variant()` before timing.

## 2. Correctness & Parity

- **Upstream test suite:** `test/test_tomopy/test_sim/test_project.py` + `test/test_tomopy/test_recon/test_algorithm.py` (`-k "not sirt_accel and not mlem_accel and not mkl"`): **`18 passed, 0 failed`** on **Stock**, **Rattle Opt**, and **Backport**.
- **Phantom parity (Stock vs Rattle Opt vs Backport):** On all four ported workloads (`project_256`, `fbp_256`, `art_128_10it`, `art_256_5it`) over synthetic `tomopy.misc.phantom.shepp3d` phantoms:
  - `max_abs_diff = 0.00e+00`, `rmse = 0.00e+00`, **`max_ulp_diff = 0`**, **`diff_bytes = 0`**, `non_finite = 0`.
- **Untouched control (`gridrec_256`):** Byte-identical `libtomo-gridrec.so` (`sha256: 1293e2e6...`) across all three arms.

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `cc (GCC) 16.2.1`.  
**Protocol:** 3 persistent process-isolated workers (`LD_LIBRARY_PATH` per arm), seeded-shuffled interleaved order (`seed=20261221`), `OMP_NUM_THREADS=1`, pinned to CPU 0 (`taskset -c 0`, 15 rounds; multi-core `ncore=4` pinned to CPUs 0–3, 11 rounds). Bootstrap 95% CIs (`10,000` resamples). Hardware counters via Linux user-space `perf_event_open`.

### Gate R (Direct C ABI Kernel) & Gate P (Profiled Kernel Share & Amdahl Prediction)

| Workload | Gate R Stock (ms) | Gate R Rattle | Gate R Backport | Gate P Share `f` | Amdahl Pred (Rattle / Backport) |
|---|---:|---:|---:|---:|---:|
| `project_256` (`8×256²`, 180°) | 160.45 | **1.88×** (85.19 ms) | **1.75×** (91.73 ms) | 94.8% | `1.80×` / `1.68×` |
| `fbp_256` (`8×256²`, 180°) | 790.61 | **4.09×** (193.39 ms) | **3.38×** (234.09 ms) | 99.1% | `3.98×` / `3.31×` |
| `art_128_10it` (`4×128²`, 180°, 10 it) | 389.80 | **2.74×** (142.28 ms) | **2.47×** (158.03 ms) | 100.0% | `2.74×` / `2.47×` |
| `art_256_5it` (`2×256²`, 180°, 5 it) | 650.16 | **3.64×** (178.73 ms) | **3.41×** (190.78 ms) | 100.0% | `3.64×` / `3.41×` |

### Gate M (End-to-End Unmodified TomoPy API, `ncore=1`, CPU 0)

| TomoPy Call | Stock Median (slices/s) | Rattle Opt Median (95% CI) | Backport Median (95% CI) | Instructions (Stock → Rattle) | IPC (Stock → Rattle) |
|---|---:|---:|---:|---:|---:|
| `tomopy.recon(..., 'fbp', 'shepp')` `8×256²` | 795.67 ms (10.1 sl/s) | **203.52 ms · 3.91×** `[3.87..3.93]` (39.3 sl/s) | **244.02 ms · 3.26×** `[3.23..3.28]` (32.8 sl/s) | 11.26B → **3.90B** (`2.89×` fewer) | 2.86 → **4.03** |
| `tomopy.recon(..., 'art', 5 it)` `2×256²` | 649.36 ms (3.1 sl/s) | **192.15 ms · 3.38×** `[3.35..3.39]` (10.4 sl/s) | **205.19 ms · 3.16×** `[3.15..3.17]` (9.7 sl/s) | 9.41B → **3.02B** (`3.12×` fewer) | 2.93 → **3.41** |
| `tomopy.recon(..., 'art', 10 it)` `4×128²` | 389.16 ms (10.3 sl/s) | **146.91 ms · 2.65×** `[2.63..2.66]` (27.2 sl/s) | **162.18 ms · 2.40×** `[2.39..2.41]` (24.7 sl/s) | 6.08B → **2.75B** (`2.21×` fewer) | 3.20 → **3.96** |
| `tomopy.project(..., pad=False)` `8×256²` | 169.31 ms (47.3 sl/s) | **95.83 ms · 1.77×** `[1.76..1.78]` (83.5 sl/s) | **106.74 ms · 1.59×** `[1.58..1.59]` (74.9 sl/s) | 2.41B → **1.34B** (`1.80×` fewer) | 3.02 → **3.15** |
| *Control:* `tomopy.recon(..., 'gridrec')` `8×256²` | 10.91 ms (733.5 sl/s) | 10.76 ms · **1.01×** `[1.01..1.02]` | 10.62 ms · **1.03×** `[1.02..1.03]` | 91.9M → 91.8M | 1.73 → 1.77 |

### Multi-Core Scaling (`ncore=4`, CPUs 0–3, 11 Interleaved Rounds)

| TomoPy Call (`ncore=4`) | Stock Median (slices/s) | Rattle Opt Median (95% CI) | Backport Median (95% CI) |
|---|---:|---:|---:|
| `fbp_256_4c` (`16×256²`, 180°) | 409.53 ms (39.1 sl/s) | **102.45 ms · 4.00×** `[3.95..4.08]` (156.2 sl/s) | **125.01 ms · 3.28×** `[3.25..3.34]` (128.0 sl/s) |
| `art_128_10it_4c` (`16×128²`, 180°, 10 it) | 393.49 ms (40.7 sl/s) | **155.94 ms · 2.52×** `[2.46..2.56]` (102.6 sl/s) | **166.42 ms · 2.36×** `[2.25..2.39]` (96.1 sl/s) |

**Prediction vs. measurement:** All four single-core Gate M speedups track Gate P Amdahl predictions within 2–7% (`fbp_256`: predicted `3.98×`, measured `3.91×`; `project_256`: predicted `1.80×`, measured `1.77×`). The small ~7% gap on `art_256_5it` (`3.64×` pred vs `3.38×` measured) reflects Python-side `tomopy.recon` contiguous-copy/init allocation overhead that is amortized differently on a 2-slice buffer. On `fbp_256`, stock `fbp.c` recomputes Siddon ray geometry and trigonometry per slice inside the outer slice loop, so AVX2 `calc_and_trim_coords` + `calc_dist` + hoisted tables cut executed instructions by `2.89×` and raise IPC from `2.86` to `4.03`.

## 4. Caveats & Scope

- **Scope of ported algorithms:** Only `project`, `fbp`, and `art` in `libtomo-recon.so` are replaced. `gridrec` (FFTW3-based `libtomo-gridrec.so`, measured above at `1.01×` as a control), `bart`/`sirt`, `osem`/`mlem`, `tv`, `grad`, and `tikh` remain stock upstream code.
- **ART ray-geometry cache memory:** `art_opt` caches `(indi, dist)` across `num_iter` in a per-thread workspace of `dt × dx × (nx + ny + 2)` entries (~188 MB per thread at `256² × 180°`). Workloads with `num_iter == 1` pay the cache-write cost without replay benefit; speedups grow with `num_iter`.
- **Baseline:** Built from source with TomoPy's default Release CMake flags (`TOMOPY_USE_ARCH=OFF`, GCC 16.2 `-O3 -fopenmp-simd`, no CUDA/OpenCV/MKL), matching conda-forge CPU `libtomo`.

## 5. Reproduce

```bash
./dsp_flow/tomopy_libtomo/downstream/tomopy/build
./dsp_flow/tomopy_libtomo/downstream/tomopy/run --rounds 15 --mc-rounds 11
```

Full machine-readable measurements: [`results.json`](results.json). Fork with proved sources and backport: [offlineartisan/tomopy (`rattle/tomopy_libtomo`)](https://github.com/offlineartisan/tomopy/tree/HEAD/rattle/tomopy_libtomo).
