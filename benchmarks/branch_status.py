"""Compare two connected branch configurations at matched steady-state operating points."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from threadpoolctl import threadpool_limits

from tpu_acpf.electrical import Network
from tpu_acpf.factorization import prepare_factors
from scale_benchmark import validate
from tpu_acpf.solver import solve_group

BASE = "texas2000"
OUTAGE = "texas_branch1893_open"
LINE = "1893"


def prepare(work):
    base = work / BASE
    outage = work / OUTAGE
    outage.mkdir(parents=True, exist_ok=True)
    network = json.loads((base / "network.json").read_bytes())
    if network["branch"][LINE]["br_status"] != 1:
        raise ValueError("Selected branch must be in service in the base state")
    network["branch"][LINE]["br_status"] = 0
    if not Network.read(network).connected:
        raise ValueError("This paired test requires a connected post-outage network")
    (outage / "network.json").write_text(
        json.dumps(network, sort_keys=True, separators=(",", ":")) + "\n"
    )
    (outage / "profiles.json").write_bytes((base / "profiles.json").read_bytes())


def run(work, out, required, repeats):
    dev = jax.devices()[0]
    if required and dev.platform != required:
        raise RuntimeError(f"Requested {required}, got {dev.platform}")
    folders = [work / BASE, work / OUTAGE]
    networks = []
    for f in folders:
        networks.append(Network.read(json.loads((f / "network.json").read_bytes())))
    if set(networks[0].branch) - set(networks[1].branch) != {int(LINE)}:
        raise ValueError("Unexpected outage topology")
    profiles = json.loads((folders[0] / "profiles.json").read_bytes())
    n = len(profiles)
    meta = [json.loads((f / "julia_timing.json").read_bytes()) for f in folders]
    if meta[0]["sha256"]["profiles.json"] != meta[1]["sha256"]["profiles.json"]:
        raise ValueError("Operating points differ")
    for f, m, net in zip(folders, meta, networks, strict=True):
        if list(net.bus) != m["ordered_bus_ids"]:
            raise ValueError("Inconsistent Julia bus IDs")
        for name, h in m["sha256"].items():
            with (f / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != h:
                    raise ValueError("Reference hash mismatch")
    nets = [
        [
            replace(
                net,
                p=net.p * p,
                q=net.q * q,
                load=net.load.real * p + 1j * net.load.imag * q,
            )
            for p, q in profiles
        ]
        for net in networks
    ]
    with threadpool_limits(limits=2, user_api="blas"):
        start = perf_counter()
        fs = [prepare_factors(net, False)[0] for net in networks]
        setup = perf_counter() - start

        def solve_pair():
            volt = [
                solve_group(group, "refined", factor)
                for group, factor in zip(nets, fs, strict=True)
            ]
            diff = np.max(np.abs(np.abs(volt[1]) - np.abs(volt[0])), axis=1)
            return volt, diff

        start = perf_counter()
        volt, diff = solve_pair()
        first = perf_counter() - start
        times = []
        for _ in range(repeats):
            start = perf_counter()
            volt, diff = solve_pair()
            times.append(perf_counter() - start)
    refs = [
        np.memmap(f / "julia_v.f64", dtype="<f8", mode="r", shape=(n, 2, len(net.bus)))
        for f, net in zip(folders, networks, strict=True)
    ]
    metrics = [
        validate(group, v, ref, m["valid"])
        for group, v, ref, m in zip(nets, volt, refs, meta, strict=True)
    ]
    if any(m["valid"] != n for m in metrics):
        raise ValueError(f"Paired numerical validation failed: {metrics}")
    julia_diff = np.max(np.abs(refs[1][:, 0, :] - refs[0][:, 0, :]), axis=1)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired_states.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "profile",
                "p_scale",
                "q_scale",
                "min_vm_available_pu",
                "min_vm_unavailable_pu",
                "max_abs_delta_vm_pu",
                "julia_max_abs_delta_vm_pu",
            ]
        )
        for i, (p, q) in enumerate(profiles):
            w.writerow(
                [
                    i,
                    p,
                    q,
                    float(np.min(np.abs(volt[0][i]))),
                    float(np.min(np.abs(volt[1][i]))),
                    diff[i],
                    julia_diff[i],
                ]
            )
    result = dict(
        synthetic_line_id=LINE,
        buses=len(networks[0].bus),
        operating_states=n,
        solves=2 * n,
        valid=[m["valid"] for m in metrics],
        backend=dev.platform,
        device=dev.device_kind,
        mode="refined",
        setup_both_s=setup,
        first_pair_s_including_compile=first,
        warm_pair_s=times,
        median_pair_s=float(np.median(times)),
        max_abs_delta_vm_quantiles_pu=np.quantile(diff, [0, 0.5, 0.95, 1]).tolist(),
        delta_comparison_max_error_pu=float(np.max(np.abs(diff - julia_diff))),
        validation=metrics,
        input_sha256=[m["sha256"] for m in meta],
    )
    (out / ("gpu.json" if dev.platform == "gpu" else "tpu.json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{n} paired operating points; both topologies passed; median time {np.median(times):.3f}s; voltage-change range {diff.min():.6g}–{diff.max():.6g} p.u.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--require-backend", choices=["tpu", "cpu", "gpu"])
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.repeats < 1:
        p.error("Repeats must be positive")
    if a.prepare:
        prepare(a.work)
    elif a.out:
        run(a.work, a.out, a.require_backend, a.repeats)
    else:
        p.error("Provide --prepare or --out")
