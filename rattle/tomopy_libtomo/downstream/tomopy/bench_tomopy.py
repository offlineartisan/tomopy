#!/usr/bin/env python3
"""
TomoPy Downstream Benchmark Harness (Gates R, P, and M).

Runs inside the unmodified TomoPy Python package, swapping ONLY libtomo-recon.so
via LD_LIBRARY_PATH (verified via /proc/self/maps and symbol check):
  - stock:    unmodified TomoPy CMake Release build (-O3 -fopenmp-simd, TOMOPY_USE_ARCH=OFF)
  - rattle:   proved 0-axiom Rattle AVX2 kernels (libtomopy_libtomo_rattle.so)
  - backport: pure-Rust Bucket-A backport staticlib (tomopy_libtomo_gedk, zero Rattle dep)
  - profile:  stock + nanosecond kernel timer for Gate P Amdahl fraction f

Uses 3 persistent process-isolated workers (one per arm, each bound to its own
LD_LIBRARY_PATH), warmed once and interleaved in seeded-shuffled ABAB order over
pinned CPUs.
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Linux user-space perf_event_open hardware PMU counters (cycles + instructions)
# ---------------------------------------------------------------------------
class PerfCounters:
    SYS_PERF_EVENT_OPEN = 298
    PERF_TYPE_HARDWARE = 0
    PERF_COUNT_HW_CPU_CYCLES = 0
    PERF_COUNT_HW_INSTRUCTIONS = 1
    PERF_EVENT_IOC_RESET = 0x2403
    PERF_EVENT_IOC_ENABLE = 0x2400
    PERF_EVENT_IOC_DISABLE = 0x2401

    def __init__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fds = {}
        for name, cfg in [
            ("cycles", self.PERF_COUNT_HW_CPU_CYCLES),
            ("instructions", self.PERF_COUNT_HW_INSTRUCTIONS),
        ]:
            # disabled=1 (bit 0), exclude_kernel=1 (bit 5), exclude_hv=1 (bit 6)
            flags = (1 << 0) | (1 << 5) | (1 << 6)
            attr = struct.pack("IIQQQQQ", self.PERF_TYPE_HARDWARE, 128, cfg, 0, 0, 0, flags)
            attr += b"\x00" * (128 - len(attr))
            fd = self.libc.syscall(self.SYS_PERF_EVENT_OPEN, attr, 0, -1, -1, 0)
            if fd >= 0:
                self.fds[name] = fd

    def start(self):
        import fcntl
        for fd in self.fds.values():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_RESET, 0)
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_ENABLE, 0)

    def stop(self):
        import fcntl
        out = {}
        for name, fd in self.fds.items():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_DISABLE, 0)
            out[name] = struct.unpack("Q", os.read(fd, 8))[0]
        return out

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


# ---------------------------------------------------------------------------
# Workload definitions (synthetic Shepp-Logan 3D phantoms, zero external data)
# ---------------------------------------------------------------------------
WORKLOADS_1C = [
    {"id": "project_256",   "algo": "project", "size": 256, "slices": 8,  "nang": 180, "num_iter": 0,  "ncore": 1},
    {"id": "fbp_256",       "algo": "fbp",     "size": 256, "slices": 8,  "nang": 180, "num_iter": 0,  "ncore": 1},
    {"id": "art_128_10it",  "algo": "art",     "size": 128, "slices": 4,  "nang": 180, "num_iter": 10, "ncore": 1},
    {"id": "art_256_5it",   "algo": "art",     "size": 256, "slices": 2,  "nang": 180, "num_iter": 5,  "ncore": 1},
    {"id": "gridrec_256",   "algo": "gridrec", "size": 256, "slices": 8,  "nang": 180, "num_iter": 0,  "ncore": 1},
]

WORKLOADS_MC = [
    {"id": "fbp_256_4c",      "algo": "fbp", "size": 256, "slices": 16, "nang": 180, "num_iter": 0,  "ncore": 4},
    {"id": "art_128_10it_4c", "algo": "art", "size": 128, "slices": 16, "nang": 180, "num_iter": 10, "ncore": 4},
]


def build_inputs(cache_dir: Path):
    """Generate and cache deterministic Shepp-Logan phantoms + sinograms using stock tomopy."""
    import numpy as np
    import tomopy

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = {(w["size"], w["slices"], w["nang"]) for w in WORKLOADS_1C + WORKLOADS_MC}
    for size, slices, nang in sorted(needed):
        tag = f"shepp_{size}_{slices}s_{nang}a"
        obj_p = cache_dir / f"{tag}_obj.npy"
        sino_p = cache_dir / f"{tag}_sino.npy"
        ang_p = cache_dir / f"{tag}_ang.npy"
        if obj_p.exists() and sino_p.exists() and ang_p.exists():
            continue
        full = tomopy.misc.phantom.shepp3d(size=size).astype(np.float32)
        start = (size - slices) // 2
        obj = np.ascontiguousarray(full[start : start + slices])
        ang = tomopy.angles(nang).astype(np.float32)
        sino = tomopy.project(obj, ang, pad=False, ncore=1).astype(np.float32)
        np.save(obj_p, obj)
        np.save(sino_p, sino)
        np.save(ang_p, ang)


def load_all_inputs(cache_dir: Path):
    import numpy as np
    data = {}
    for w in WORKLOADS_1C + WORKLOADS_MC:
        tag = f"shepp_{w['size']}_{w['slices']}s_{w['nang']}a"
        if tag not in data:
            data[tag] = (
                np.load(cache_dir / f"{tag}_obj.npy"),
                np.load(cache_dir / f"{tag}_sino.npy"),
                np.load(cache_dir / f"{tag}_ang.npy"),
            )
    return data


def verify_loaded_library(expected_arm: str):
    from tomopy.util.extern.recon import LIB_TOMOPY_RECON

    variant = "stock"
    if hasattr(LIB_TOMOPY_RECON, "tomopy_demo_variant"):
        LIB_TOMOPY_RECON.tomopy_demo_variant.restype = ctypes.c_char_p
        variant = LIB_TOMOPY_RECON.tomopy_demo_variant().decode("ascii")

    mapped = sorted(
        {
            line.strip().split()[-1]
            for line in open("/proc/self/maps", "r")
            if "libtomo-recon.so" in line or "libtomopy_libtomo_rattle.so" in line
        }
    )
    expected_variant = {
        "stock": "stock",
        "rattle": "rattle-opt",
        "backport": "rust-backport",
        "profile": "stock-profile",
    }[expected_arm]
    if variant != expected_variant:
        raise RuntimeError(f"Expected variant {expected_variant}, got {variant} (maps={mapped})")
    if not any(f"install-{expected_arm}/lib/libtomo-recon.so" in p for p in mapped):
        raise RuntimeError(f"Wrong libtomo-recon.so mapped for {expected_arm}: {mapped}")
    return variant, mapped


def run_tomopy_api(w: dict, obj, sino, ang):
    import numpy as np
    import tomopy
    algo = w["algo"]
    ncore = w["ncore"]
    if algo == "project":
        return tomopy.project(obj, ang, pad=False, ncore=ncore)
    elif algo == "fbp":
        return tomopy.recon(sino, ang, algorithm="fbp", filter_name="shepp", ncore=ncore)
    elif algo == "art":
        return tomopy.recon(sino, ang, algorithm="art", num_iter=w["num_iter"], ncore=ncore)
    elif algo == "gridrec":
        init = np.zeros((w["slices"], w["size"], w["size"]), dtype=np.float32)
        return tomopy.recon(sino, ang, algorithm="gridrec", filter_name="shepp", init_recon=init, ncore=ncore)
    else:
        raise ValueError(algo)


def run_raw_kernel(w: dict, obj, sino, ang):
    """Gate R: direct C ABI call into LIB_TOMOPY_RECON (no Python pre-filtering/dispatch)."""
    import numpy as np
    from tomopy.util.extern.recon import LIB_TOMOPY_RECON
    import tomopy.util.dtype as dtype

    algo = w["algo"]
    if algo == "project":
        oy, ox, oz = obj.shape
        dt = len(ang)
        dx = ox
        dy = oy
        center = np.full(dy, dx / 2.0, dtype=np.float32)
        out = np.zeros((dy, dt, dx), dtype=np.float32)
        LIB_TOMOPY_RECON.project.restype = None
        LIB_TOMOPY_RECON.project(
            dtype.as_c_float_p(obj), dtype.as_c_int(oy), dtype.as_c_int(ox), dtype.as_c_int(oz),
            dtype.as_c_float_p(out), dtype.as_c_int(dy), dtype.as_c_int(dt), dtype.as_c_int(dx),
            dtype.as_c_float_p(center), dtype.as_c_float_p(ang),
        )
        return out
    elif algo == "fbp":
        sino_c = np.ascontiguousarray(np.swapaxes(sino, 0, 1), dtype=np.float32)
        dy, dt, dx = sino_c.shape
        center = np.full(dy, dx / 2.0, dtype=np.float32)
        recon = np.full((dy, dx, dx), 1e-6, dtype=np.float32)
        fpar = np.array([0.5, 8.0], dtype=np.float32)
        LIB_TOMOPY_RECON.fbp.restype = None
        LIB_TOMOPY_RECON.fbp(
            dtype.as_c_float_p(sino_c), dtype.as_c_int(dy), dtype.as_c_int(dt), dtype.as_c_int(dx),
            dtype.as_c_float_p(center), dtype.as_c_float_p(ang), dtype.as_c_float_p(recon),
            dtype.as_c_int(dx), dtype.as_c_int(dx), ctypes.c_char_p(b"shepp"), dtype.as_c_float_p(fpar),
        )
        return recon
    elif algo == "art":
        sino_c = np.ascontiguousarray(np.swapaxes(sino, 0, 1), dtype=np.float32)
        dy, dt, dx = sino_c.shape
        center = np.full(dy, dx / 2.0, dtype=np.float32)
        recon = np.full((dy, dx, dx), 1e-6, dtype=np.float32)
        LIB_TOMOPY_RECON.art.restype = None
        LIB_TOMOPY_RECON.art(
            dtype.as_c_float_p(sino_c), dtype.as_c_int(dy), dtype.as_c_int(dt), dtype.as_c_int(dx),
            dtype.as_c_float_p(center), dtype.as_c_float_p(ang), dtype.as_c_float_p(recon),
            dtype.as_c_int(dx), dtype.as_c_int(dx), dtype.as_c_int(w["num_iter"]),
        )
        return recon
    else:
        raise ValueError(algo)


def worker_server(args):
    """Persistent process-isolated worker handling JSON-line commands on stdin."""
    import numpy as np

    cache_dir = Path(args.cache_dir)
    if args.mode == "prepare":
        verify_loaded_library("stock")
        build_inputs(cache_dir)
        print(json.dumps({"prepared": True}), flush=True)
        return

    variant, mapped = verify_loaded_library(args.arm)
    inputs = load_all_inputs(cache_dir)
    perf = PerfCounters()

    # Announce readiness + verified library identity
    print(json.dumps({"ready": True, "arm": args.arm, "variant": variant, "mapped": mapped}), flush=True)

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req["cmd"]

            if cmd == "quit":
                break

            elif cmd == "parity":
                out_dir = Path(req["parity_dir"]) / args.arm
                out_dir.mkdir(parents=True, exist_ok=True)
                for w in WORKLOADS_1C:
                    tag = f"shepp_{w['size']}_{w['slices']}s_{w['nang']}a"
                    obj, sino, ang = inputs[tag]
                    res = run_tomopy_api(w, obj, sino, ang)
                    np.save(out_dir / f"{w['id']}.npy", res.astype(np.float32))
                print(json.dumps({"ok": True}), flush=True)

            elif cmd == "profile":
                from tomopy.util.extern.recon import LIB_TOMOPY_RECON
                LIB_TOMOPY_RECON.tomopy_prof_reset.restype = None
                for fn in (
                    "tomopy_prof_project_ns",
                    "tomopy_prof_fbp_ns",
                    "tomopy_prof_art_ns",
                    "tomopy_prof_project_calls",
                    "tomopy_prof_fbp_calls",
                    "tomopy_prof_art_calls",
                ):
                    getattr(LIB_TOMOPY_RECON, fn).restype = ctypes.c_uint64
                out = {"profiles": {}}
                for w in WORKLOADS_1C:
                    if w["algo"] == "gridrec":
                        continue
                    tag = f"shepp_{w['size']}_{w['slices']}s_{w['nang']}a"
                    obj, sino, ang = inputs[tag]
                    run_tomopy_api(w, obj, sino, ang)  # warmup
                    tot_list, kern_list = [], []
                    calls = 0
                    for _ in range(5):
                        LIB_TOMOPY_RECON.tomopy_prof_reset()
                        t0 = time.perf_counter_ns()
                        run_tomopy_api(w, obj, sino, ang)
                        tot_ns = time.perf_counter_ns() - t0
                        kern_ns = getattr(LIB_TOMOPY_RECON, f"tomopy_prof_{w['algo']}_ns")()
                        calls = getattr(LIB_TOMOPY_RECON, f"tomopy_prof_{w['algo']}_calls")()
                        tot_list.append(tot_ns)
                        kern_list.append(kern_ns)
                    tot_med = statistics.median(tot_list)
                    kern_med = statistics.median(kern_list)
                    f = min(1.0, kern_med / tot_med) if tot_med > 0 else 0.0
                    out["profiles"][w["id"]] = {
                        "total_ms_median": tot_med / 1e6,
                        "kernel_ms_median": kern_med / 1e6,
                        "kernel_share_f": f,
                        "calls_per_run": int(calls),
                    }
                print(json.dumps(out), flush=True)

            elif cmd in ("warmup_r", "warmup_m", "warmup_mc"):
                w_list = (
                    [w for w in WORKLOADS_1C if w["algo"] in ("project", "fbp", "art")]
                    if cmd == "warmup_r"
                    else (WORKLOADS_1C if cmd == "warmup_m" else WORKLOADS_MC)
                )
                for w in w_list:
                    tag = f"shepp_{w['size']}_{w['slices']}s_{w['nang']}a"
                    obj, sino, ang = inputs[tag]
                    if cmd == "warmup_r":
                        run_raw_kernel(w, obj, sino, ang)
                    else:
                        run_tomopy_api(w, obj, sino, ang)
                print(json.dumps({"warmed": True}), flush=True)

            elif cmd in ("gate_r", "gate_m", "gate_m_mc"):
                w_list = (
                    [w for w in WORKLOADS_1C if w["algo"] in ("project", "fbp", "art")]
                    if cmd == "gate_r"
                    else (WORKLOADS_1C if cmd == "gate_m" else WORKLOADS_MC)
                )
                measurements = {}
                for w in w_list:
                    tag = f"shepp_{w['size']}_{w['slices']}s_{w['nang']}a"
                    obj, sino, ang = inputs[tag]
                    perf.start()
                    t0 = time.perf_counter_ns()
                    if cmd == "gate_r":
                        _ = run_raw_kernel(w, obj, sino, ang)
                    else:
                        _ = run_tomopy_api(w, obj, sino, ang)
                    dt_ns = time.perf_counter_ns() - t0
                    pmu = perf.stop()
                    measurements[w["id"]] = {
                        "wall_s": dt_ns / 1e9,
                        "cycles": pmu.get("cycles"),
                        "instructions": pmu.get("instructions"),
                    }
                print(json.dumps({"measurements": measurements}), flush=True)

            else:
                raise ValueError(f"Unknown cmd: {cmd}")
    finally:
        perf.close()


# ---------------------------------------------------------------------------
# Persistent worker client & statistics
# ---------------------------------------------------------------------------
class WorkerProc:
    def __init__(self, demo_dir: Path, arm: str, pin_cpus: str):
        work = demo_dir / "work"
        py = str(work / "venv" / "bin" / "python")
        lib_dir = str(work / f"install-{arm}" / "lib")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = lib_dir
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        cmd = [
            "taskset", "-c", pin_cpus,
            py, str(Path(__file__).resolve()),
            "--worker", "--arm", arm, "--mode", "server",
            "--cache-dir", str(work / "inputs"),
        ]
        self.proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker {arm} failed to start")
        self.info = json.loads(line)
        assert self.info.get("ready"), self.info

    def call(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Worker terminated unexpectedly")
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def bootstrap_median_ci(samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n = len(samples)
    meds = sorted(
        statistics.median([samples[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_boot)
    )
    return statistics.median(samples), meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


def bootstrap_ratio_ci(num_samples, den_samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n1, n2 = len(num_samples), len(den_samples)
    ratios = sorted(
        statistics.median([num_samples[rng.randrange(n1)] for _ in range(n1)])
        / statistics.median([den_samples[rng.randrange(n2)] for _ in range(n2)])
        for _ in range(n_boot)
    )
    med = statistics.median(num_samples) / statistics.median(den_samples)
    return med, ratios[int(0.025 * n_boot)], ratios[int(0.975 * n_boot)]


def compare_arrays(a, b):
    import numpy as np
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    max_abs = float(np.max(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ai = a.view(np.int32).astype(np.int64)
    bi = b.view(np.int32).astype(np.int64)
    ao = np.where(ai < 0, 0x80000000 - ai, ai)
    bo = np.where(bi < 0, 0x80000000 - bi, bi)
    max_ulp = int(np.max(np.abs(ao - bo)))
    diff_bytes = int(np.sum(a.view(np.uint8) != b.view(np.uint8)))
    nan_inf = int(np.sum(~np.isfinite(b)))
    return {
        "shape": list(a.shape),
        "max_abs_diff": max_abs,
        "rmse": rmse,
        "max_ulp_diff": max_ulp,
        "diff_bytes": diff_bytes,
        "non_finite": nan_inf,
    }


def pmu_summary(entries):
    cyc = [e["cycles"] for e in entries if e.get("cycles")]
    ins = [e["instructions"] for e in entries if e.get("instructions")]
    if not cyc or not ins:
        return None
    mc, mi = statistics.median(cyc), statistics.median(ins)
    return {"cycles_median": int(mc), "instructions_median": int(mi), "ipc": mi / mc if mc else 0.0}


def orchestrate(args):
    import numpy as np

    demo_dir = Path(__file__).resolve().parent
    work = demo_dir / "work"
    rounds = args.rounds
    mc_rounds = args.mc_rounds
    arms = ["stock", "rattle", "backport"]
    rng = random.Random(args.seed)

    print("[TomoPy Demo] Preparing deterministic Shepp-Logan phantom inputs...", flush=True)
    py = str(work / "venv" / "bin" / "python")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(work / "install-stock" / "lib")
    subprocess.run(
        ["taskset", "-c", "0", py, str(Path(__file__).resolve()),
         "--worker", "--arm", "stock", "--mode", "prepare", "--cache-dir", str(work / "inputs")],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )

    parity_dir = work / "parity"
    if parity_dir.exists():
        shutil.rmtree(parity_dir)

    # Spawn 3 persistent process-isolated workers pinned to CPU 0
    workers_1c = {arm: WorkerProc(demo_dir, arm, "0") for arm in arms}
    arm_meta = {arm: {"variant": w.info["variant"], "mapped": w.info["mapped"]} for arm, w in workers_1c.items()}

    try:
        # 1. Parity check across all arms
        print("[TomoPy Demo] Checking numerical parity across all arms...", flush=True)
        for arm in arms:
            workers_1c[arm].call({"cmd": "parity", "parity_dir": str(parity_dir)})

        parity = {}
        for w in WORKLOADS_1C:
            wid = w["id"]
            if w["algo"] == "gridrec":
                # gridrec runs in unmodified libtomo-gridrec.so (verify byte-identical binary)
                hashes = {
                    arm: hashlib.sha256((work / f"install-{arm}" / "lib" / "libtomo-gridrec.so").read_bytes()).hexdigest()
                    for arm in arms
                }
                parity[wid] = {"untouched_libtomo_gridrec_sha256": hashes, "identical_binary": len(set(hashes.values())) == 1}
                print(f"  parity {wid:15s}: untouched libtomo-gridrec.so sha256 identical={parity[wid]['identical_binary']}", flush=True)
                continue
            a = np.load(parity_dir / "stock" / f"{wid}.npy")
            b1 = np.load(parity_dir / "rattle" / f"{wid}.npy")
            b2 = np.load(parity_dir / "backport" / f"{wid}.npy")
            parity[wid] = {
                "rattle_vs_stock": compare_arrays(a, b1),
                "backport_vs_stock": compare_arrays(a, b2),
                "rattle_vs_backport": compare_arrays(b1, b2),
            }
            r_s = parity[wid]["rattle_vs_stock"]
            b_s = parity[wid]["backport_vs_stock"]
            r_b = parity[wid]["rattle_vs_backport"]
            print(
                f"  parity {wid:15s}: rattle-vs-stock max_abs={r_s['max_abs_diff']:.2e} (ulp={r_s['max_ulp_diff']}) | "
                f"backport-vs-stock max_abs={b_s['max_abs_diff']:.2e} (ulp={b_s['max_ulp_diff']}) | "
                f"rattle-vs-backport ulp={r_b['max_ulp_diff']}",
                flush=True,
            )

        # 2. Gate R: Raw C kernel re-baseline vs compiled stock libtomo-recon.so
        print(f"[TomoPy Demo] Gate R: warming + {rounds} interleaved rounds (direct C ABI on CPU 0)...", flush=True)
        for arm in arms:
            workers_1c[arm].call({"cmd": "warmup_r"})
        raw_r = {arm: {} for arm in arms}
        for r in range(rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                res = workers_1c[arm].call({"cmd": "gate_r"})
                for wid, m in res["measurements"].items():
                    raw_r[arm].setdefault(wid, []).append(m)
            if (r + 1) % 5 == 0:
                print(f"  Gate R progress: {r+1}/{rounds}", flush=True)

        gate_r = {}
        for w in WORKLOADS_1C:
            if w["algo"] not in ("project", "fbp", "art"):
                continue
            wid = w["id"]
            s_a = [m["wall_s"] for m in raw_r["stock"][wid]]
            s_b1 = [m["wall_s"] for m in raw_r["rattle"][wid]]
            s_b2 = [m["wall_s"] for m in raw_r["backport"][wid]]
            a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
            b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
            b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
            sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
            sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
            gate_r[wid] = {
                "stock_s": {"median": a_med, "ci95": [a_lo, a_hi], "pmu": pmu_summary(raw_r["stock"][wid])},
                "rattle_s": {"median": b1_med, "ci95": [b1_lo, b1_hi], "pmu": pmu_summary(raw_r["rattle"][wid])},
                "backport_s": {"median": b2_med, "ci95": [b2_lo, b2_hi], "pmu": pmu_summary(raw_r["backport"][wid])},
                "rattle_speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
                "backport_speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
            }
            print(
                f"  Gate R {wid:15s}: stock={a_med*1e3:7.2f}ms | "
                f"rattle={b1_med*1e3:6.2f}ms ({sp1:.2f}x) | "
                f"backport={b2_med*1e3:6.2f}ms ({sp2:.2f}x)",
                flush=True,
            )

        # 3. Gate P: Profile kernel share f inside unmodified TomoPy & compute Amdahl predictions
        print("[TomoPy Demo] Gate P: profiling stock libtomo-recon.so share inside TomoPy API...", flush=True)
        prof_worker = WorkerProc(demo_dir, "profile", "0")
        try:
            prof_res = prof_worker.call({"cmd": "profile"})
        finally:
            prof_worker.close()

        gate_p = {}
        for wid, pinfo in prof_res["profiles"].items():
            f = pinfo["kernel_share_f"]
            s1 = gate_r[wid]["rattle_speedup"]["median"]
            s2 = gate_r[wid]["backport_speedup"]["median"]
            pred1 = 1.0 / ((1.0 - f) + f / s1)
            pred2 = 1.0 / ((1.0 - f) + f / s2)
            gate_p[wid] = {
                **pinfo,
                "gate_r_s_rattle": s1,
                "gate_r_s_backport": s2,
                "amdahl_pred_rattle": pred1,
                "amdahl_pred_backport": pred2,
            }
            print(
                f"  Gate P {wid:15s}: f={f*100:5.1f}% | "
                f"Amdahl pred rattle={pred1:.2f}x, backport={pred2:.2f}x",
                flush=True,
            )

        # 4. Gate M: End-to-End TomoPy API (single-core CPU 0, interleaved rounds)
        print(f"[TomoPy Demo] Gate M (1-core CPU 0): warming + {rounds} interleaved rounds...", flush=True)
        for arm in arms:
            workers_1c[arm].call({"cmd": "warmup_m"})
        raw_m = {arm: {} for arm in arms}
        for r in range(rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                res = workers_1c[arm].call({"cmd": "gate_m"})
                for wid, m in res["measurements"].items():
                    raw_m[arm].setdefault(wid, []).append(m)
            if (r + 1) % 5 == 0:
                print(f"  Gate M progress: {r+1}/{rounds}", flush=True)

        gate_m = {}
        for w in WORKLOADS_1C:
            wid = w["id"]
            slices = w["slices"]
            s_a = [m["wall_s"] for m in raw_m["stock"][wid]]
            s_b1 = [m["wall_s"] for m in raw_m["rattle"][wid]]
            s_b2 = [m["wall_s"] for m in raw_m["backport"][wid]]
            a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
            b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
            b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
            sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
            sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
            gate_m[wid] = {
                "workload": w,
                "stock": {
                    "wall_s": {"median": a_med, "ci95": [a_lo, a_hi]},
                    "slices_per_s": slices / a_med,
                    "pmu": pmu_summary(raw_m["stock"][wid]),
                },
                "rattle": {
                    "wall_s": {"median": b1_med, "ci95": [b1_lo, b1_hi]},
                    "slices_per_s": slices / b1_med,
                    "speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
                    "pmu": pmu_summary(raw_m["rattle"][wid]),
                },
                "backport": {
                    "wall_s": {"median": b2_med, "ci95": [b2_lo, b2_hi]},
                    "slices_per_s": slices / b2_med,
                    "speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
                    "pmu": pmu_summary(raw_m["backport"][wid]),
                },
            }
            print(
                f"  Gate M {wid:15s}: stock={a_med*1e3:7.2f}ms ({slices/a_med:5.1f} sl/s) | "
                f"rattle={b1_med*1e3:6.2f}ms ({sp1:.2f}x [{sp1_lo:.2f}..{sp1_hi:.2f}]) | "
                f"backport={b2_med*1e3:6.2f}ms ({sp2:.2f}x [{sp2_lo:.2f}..{sp2_hi:.2f}])",
                flush=True,
            )
    finally:
        for w in workers_1c.values():
            w.close()

    # 5. Multi-core scaling check (ncore=4, pinned CPUs 0-3)
    print(f"[TomoPy Demo] Multi-core scaling check (ncore=4, CPUs 0-3): warming + {mc_rounds} interleaved rounds...", flush=True)
    workers_mc = {arm: WorkerProc(demo_dir, arm, "0-3") for arm in arms}
    try:
        for arm in arms:
            workers_mc[arm].call({"cmd": "warmup_mc"})
        raw_mc = {arm: {} for arm in arms}
        for r in range(mc_rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                res = workers_mc[arm].call({"cmd": "gate_m_mc"})
                for wid, m in res["measurements"].items():
                    raw_mc[arm].setdefault(wid, []).append(m)
    finally:
        for w in workers_mc.values():
            w.close()

    gate_m_mc = {}
    for w in WORKLOADS_MC:
        wid = w["id"]
        slices = w["slices"]
        s_a = [m["wall_s"] for m in raw_mc["stock"][wid]]
        s_b1 = [m["wall_s"] for m in raw_mc["rattle"][wid]]
        s_b2 = [m["wall_s"] for m in raw_mc["backport"][wid]]
        a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
        b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
        b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
        sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
        sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
        gate_m_mc[wid] = {
            "workload": w,
            "stock": {"wall_s": {"median": a_med, "ci95": [a_lo, a_hi]}, "slices_per_s": slices / a_med},
            "rattle": {
                "wall_s": {"median": b1_med, "ci95": [b1_lo, b1_hi]},
                "slices_per_s": slices / b1_med,
                "speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
            },
            "backport": {
                "wall_s": {"median": b2_med, "ci95": [b2_lo, b2_hi]},
                "slices_per_s": slices / b2_med,
                "speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
            },
        }
        print(
            f"  MC-4c  {wid:15s}: stock={a_med*1e3:7.2f}ms ({slices/a_med:5.1f} sl/s) | "
            f"rattle={b1_med*1e3:6.2f}ms ({sp1:.2f}x [{sp1_lo:.2f}..{sp1_hi:.2f}]) | "
            f"backport={b2_med*1e3:6.2f}ms ({sp2:.2f}x [{sp2_lo:.2f}..{sp2_hi:.2f}])",
            flush=True,
        )

    cpu_model = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    governor = ""
    try:
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    gcc_ver = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]

    results = {
        "demo": "tomopy_libtomo -> tomopy",
        "upstream_repo": "https://github.com/tomopy/tomopy",
        "upstream_sha": "d96d857e37bcbd94b20db5b99a1c47275db83fbd",
        "host": {
            "kernel": platform.platform(),
            "cpu_model": cpu_model,
            "governor": governor,
            "compiler": gcc_ver,
            "tomopy_cmake_flags": "-O3 -DNDEBUG -std=gnu11 -fPIC -fopenmp-simd (TOMOPY_USE_ARCH=OFF)",
        },
        "protocol": {
            "rounds_1c": rounds,
            "rounds_mc": mc_rounds,
            "seed": args.seed,
            "pin_1c": "taskset -c 0",
            "pin_mc": "taskset -c 0-3",
            "interleaved": True,
            "persistent_isolated_workers": True,
        },
        "arms": arm_meta,
        "parity": parity,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m": gate_m,
        "gate_m_mc": gate_m_mc,
    }
    out_path = demo_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[TomoPy Demo] Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arm", choices=["stock", "rattle", "backport", "profile"], default="stock")
    ap.add_argument("--mode", choices=["prepare", "server"], default="server")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--mc-rounds", type=int, default=11)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()
    if args.worker:
        worker_server(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
