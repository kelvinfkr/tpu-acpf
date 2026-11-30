"""Time synchronized AC power-flow solves and check every profile against independent Julia voltages."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import csv
import gzip
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import scipy
from tpu_acpf.factorization import prepare_factors
from threadpoolctl import threadpool_limits

from compare import LIMITS
from tpu_acpf.electrical import Network
from tpu_acpf.solver import iterate, solve_group, solve_lu


def peak_rss():
    # Linux getrusage reports KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def compile_shapes(n, size, fs, mode):
    # Shape specifications avoid allocating sample voltages or running the solver during compilation.
    shape = jax.ShapeDtypeStruct((size, len(n.bus)), jnp.float32)
    idx = jax.ShapeDtypeStruct(n.pvpq.shape, jnp.int32)
    qidx = jax.ShapeDtypeStruct(n.pq.shape, jnp.int32)
    g, b, ip, iq, bp, bpp = fs
    start = perf_counter()
    if mode in ("original_lu", "lu_high"):
        ctx = (
            jax.default_matmul_precision("highest")
            if mode == "lu_high"
            else nullcontext()
        )
        with ctx:
            solve_lu.lower(g, b, bp, bpp, idx, qidx, *([shape] * 4)).compile()
    else:
        for steps in {"original": (10,), "centered": (32,), "refined": (32, 18)}[mode]:
            iterate.lower(
                g,
                b,
                ip,
                iq,
                idx,
                qidx,
                *([shape] * 8),
                centered=mode != "original",
                iterations=steps,
                differential=mode == "refined",
            ).compile()
    return perf_counter() - start


def check_profile(n, v, ref):
    f, s, r = n.outputs(v)
    jf, js, jr = n.outputs(ref)
    if not np.isfinite(jr) or jr > 1e-6:
        raise ValueError(f"Julia reference does not satisfy common injections: {jr:g}")
    delta = np.abs(f - jf) * n.base
    return dict(
        vm_max_pu=float(np.max(np.abs(np.abs(v) - np.abs(ref)))),
        angle_max_deg=float(np.max(np.abs(np.rad2deg(np.angle(v * np.conj(ref)))))),
        p_flow_max_mw=float(delta[:, [0, 2]].max()),
        q_flow_max_mvar=float(delta[:, [1, 3]].max()),
        slack_p_error_mw=float(np.max(abs((s - js).real)) * n.base),
        slack_q_error_mvar=float(np.max(abs((s - js).imag)) * n.base),
        mismatch_max_pu=r,
        julia_mismatch_max_pu=jr,
    )


def validate(nets, solution, reference, valid, writer=None):
    valid_solutions = 0
    counts = {k: 0 for k in LIMITS}
    worst = {}
    nonfinite = 0
    for index, (n, v, ref, has_ref) in enumerate(
        zip(nets, solution, reference, valid, strict=True)
    ):
        if not has_ref:
            if writer:
                writer.writerow({"profile": index, "status": "julia_unavailable"})
            continue
        if not np.isfinite(v).all():
            nonfinite += 1
            if writer:
                writer.writerow({"profile": index, "status": "nonfinite"})
            continue
        metrics = check_profile(n, v, ref[0] * np.exp(1j * ref[1]))
        passed = True
        for k, val in metrics.items():
            if np.isfinite(val):
                worst[k] = max(worst.get(k, 0.0), val)
            if k in LIMITS and not val <= LIMITS[k]:
                counts[k] += 1
                passed = False
        valid_solutions += passed
        if writer:
            writer.writerow(
                {
                    "profile": index,
                    "status": "pass" if passed else "out_of_tolerance",
                    **metrics,
                }
            )
    return dict(
        valid=int(valid_solutions),
        julia_valid=int(np.sum(valid)),
        nonfinite=nonfinite,
        threshold_violations=counts,
        worst=worst,
    )


def write_result(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def benchmark(folder, out, grid, batches, modes, repeats, backend, threads):
    folder = folder / grid
    start = perf_counter()
    device = jax.devices()[0]
    if backend and device.platform != backend:
        raise RuntimeError(f"Requested {backend}, got {device.platform}")
    init = perf_counter() - start
    refmeta = json.loads((folder / "julia_timing.json").read_text())
    scales = json.loads((folder / "profiles.json").read_text())
    for name, expected in refmeta["sha256"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(name + " hash mismatch")
    start = perf_counter()
    net = Network.read(json.loads((folder / "network.json").read_text()))
    network_s = perf_counter() - start
    if not net.connected or list(net.bus) != refmeta["ordered_bus_ids"]:
        raise ValueError("Julia and JAX network IDs or connectivity differ")
    batch_sizes = batches or json.loads((folder / "batches.json").read_text())
    if min(batch_sizes) < 1 or max(batch_sizes) > len(scales):
        raise ValueError("Invalid batch size")
    if not modes:
        modes = (["original_lu", "lu_high"] if grid == "texas2000" else []) + [
            "original",
            "centered",
            "refined",
        ]
    n = len(net.bus)
    ref = np.memmap(
        folder / "julia_v.f64", dtype="<f8", mode="r", shape=(len(scales), 2, n)
    )
    with threadpool_limits(limits=threads, user_api="blas"):
        fs, setup = prepare_factors(
            net, any(m in ("original_lu", "lu_high") for m in modes)
        )
        print(grid, "topology ready", round(setup["total_s"], 2), "s", flush=True)
        stats = device.memory_stats() or {}
        report = {
            "grid": grid,
            "buses": n,
            "branches": len(net.branch),
            "backend": device.platform,
            "device": device.device_kind,
            "device_count": len(jax.devices()),
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "system": platform.platform(),
            "cpu_threads_available": os.cpu_count(),
            "blas_threads": threads,
            "jax_init_s": init,
            "network_read_s": network_s,
            "setup": setup,
            "hbm_limit_bytes": stats.get("bytes_limit"),
            "julia": {
                k: v
                for k, v in refmeta.items()
                if k not in ("ordered_bus_ids", "valid")
            },
            "julia_converged": sum(refmeta["valid"]),
            "thresholds": LIMITS,
            "repetitions": repeats,
            "rows": [],
        }
        dest = out / (grid + ".json")
        write_result(dest, report)
        for size in batch_sizes:
            nets = [
                replace(
                    net,
                    p=net.p * p,
                    q=net.q * q,
                    load=net.load.real * p + 1j * net.load.imag * q,
                )
                for p, q in scales[:size]
            ]
            for mode in modes:
                compiled = compile_shapes(net, size, fs, mode)
                begin = perf_counter()
                volts = solve_group(nets, mode, fs)
                first = perf_counter() - begin
                timings = []
                for _ in range(repeats):
                    begin = perf_counter()
                    volts = solve_group(nets, mode, fs)
                    timings.append(perf_counter() - begin)
                med = float(np.median(timings))
                detail = out / f"{grid}-{mode}-profiles.csv.gz"
                context = (
                    gzip.open(detail, "wt", newline="")
                    if size == max(batch_sizes)
                    else nullcontext()
                )
                with context as stream:
                    writer = None
                    if stream:
                        writer = csv.DictWriter(
                            stream,
                            fieldnames=[
                                "profile",
                                "status",
                                *LIMITS,
                                "julia_mismatch_max_pu",
                            ],
                        )
                        writer.writeheader()
                    checks = validate(
                        nets, volts, ref[:size], refmeta["valid"][:size], writer
                    )
                stats = device.memory_stats() or {}
                row = dict(
                    batch=size,
                    mode=mode,
                    compile_s=compiled,
                    first_after_compile_s=first,
                    warm_s=timings,
                    median_s=med,
                    per_s=size / med,
                    valid_per_s=checks["valid"] / med,
                    process_peak_rss_bytes=peak_rss(),
                    hbm_peak_bytes=stats.get("peak_bytes_in_use"),
                    hbm_live_bytes=stats.get("bytes_in_use"),
                    **checks,
                )
                report["rows"].append(row)
                write_result(dest, report)
                print(
                    f"{grid} B={size} {mode}: {med:.3f}s, {checks['valid']}/{size} valid, {row['valid_per_s']:.1f} valid/s",
                    flush=True,
                )
                del volts
            del nets
            gc.collect()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--batches", type=int, nargs="+")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["original", "original_lu", "lu_high", "centered", "refined"],
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--blas-threads", type=int, default=2)
    p.add_argument("--require-backend", choices=["cpu", "tpu", "gpu"])
    args = p.parse_args()
    if args.repeats < 1 or args.blas_threads < 1:
        p.error("Repeats and BLAS threads must be positive")
    benchmark(
        args.work,
        args.out,
        args.grid,
        args.batches,
        args.modes,
        args.repeats,
        args.require_backend,
        args.blas_threads,
    )
