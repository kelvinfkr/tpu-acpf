"""Check a large grid against Julia using a sparse FP64 CPU solve."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from scale_benchmark import validate
from tpu_acpf.electrical import Network


def solve(net, p, q, active_lu, reactive_lu):
    pidx, qidx = net.pvpq, net.pq
    va = np.broadcast_to(net.va[:, None], p.shape).copy()
    vm = np.broadcast_to(net.vm[:, None], p.shape).copy()
    for step in range(1, 69):
        voltage = vm * np.exp(1j * va)
        power = voltage * (net.y @ voltage).conj()
        va[pidx] += active_lu.solve((p[pidx] - power.real[pidx]) / vm[pidx])
        voltage = vm * np.exp(1j * va)
        power = voltage * (net.y @ voltage).conj()
        vm[qidx] += reactive_lu.solve((q[qidx] - power.imag[qidx]) / vm[qidx])
        if step % 8 == 0:
            voltage = vm * np.exp(1j * va)
            power = voltage * (net.y @ voltage).conj()
            p_error = np.abs(p[pidx] - power.real[pidx]).max()
            q_error = np.abs(q[qidx] - power.imag[qidx]).max(initial=0.)
            if max(p_error, q_error) < 1e-9:
                break
    return (vm * np.exp(1j * va)).T, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, help="Use the first N profiles in the reference.")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    root = args.folder
    metadata = json.loads((root / "julia_timing.json").read_text())
    for filename in ("network.json", "profiles.json", "julia_v.f64"):
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"][filename]:
                raise ValueError(f"Julia input or solution hash mismatch: {filename}")
    net = Network.read(json.loads((root / "network.json").read_text()))
    if not net.connected or net.bus.tolist() != metadata["ordered_bus_ids"]:
        raise ValueError("Julia and SciPy bus IDs or connectivity differ")
    all_profiles = np.asarray(json.loads((root / "profiles.json").read_text()))
    count = len(all_profiles) if args.batch_size is None else args.batch_size
    if not 1 <= count <= len(all_profiles):
        parser.error("batch-size must select at least one and at most all reference profiles")
    profiles = all_profiles[:count]
    p = net.p[:, None] * profiles[:, 0]
    q = net.q[:, None] * profiles[:, 1]
    ref = np.memmap(root / "julia_v.f64", mode="r", dtype="<f8",
                    shape=(len(all_profiles), 2, len(net.bus)))[:count]
    times = []
    with threadpool_limits(limits=1, user_api="blas"):
        begin = perf_counter()
        active_lu, reactive_lu = map(splu, net.decoupled_matrices(sparse=True))
        setup = perf_counter() - begin
        for _ in range(args.repeats):
            begin = perf_counter()
            voltage, iterations = solve(net, p, q, active_lu, reactive_lu)
            times.append(perf_counter() - begin)
    networks = [
        replace(net, p=p[:, i], q=q[:, i],
                load=net.load.real * profile[0] + 1j * net.load.imag * profile[1])
        for i, profile in enumerate(profiles)
    ]
    metrics = validate(networks, voltage, ref, metadata["valid"][:count])
    cpu_model = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), platform.processor()
    ) if Path("/proc/cpuinfo").is_file() else platform.processor()
    report = dict(grid=root.name, backend="SciPy sparse FP64 CPU", cpu_model=cpu_model,
                  logical_cpus=os.cpu_count(), blas_threads=1, buses=len(net.bus),
                  branches=len(net.branch), profiles=count, iterations=iterations,
                  setup_s=setup, solve_s=times, median_s=median(times),
                  julia=metadata["julia"], powermodels=metadata["powermodels"],
                  sha256=metadata["sha256"], **metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{root.name}: {metrics['valid']}/{count} pass; median {report['median_s']:.3f} s")
    if metrics["valid"] != count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
