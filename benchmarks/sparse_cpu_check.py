"""Check a large grid against Julia using sparse CPU, CUDA or hybrid TPU solves."""

import argparse
from contextlib import ExitStack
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


def solve(xp, y, pidx, qidx, va0, vm0, p, q, active_solve, reactive_solve):
    va = xp.broadcast_to(va0[:, None], p.shape).copy()
    vm = xp.broadcast_to(vm0[:, None], p.shape).copy()
    p_target, q_target = p[pidx], q[qidx]
    for step in range(1, 69):
        voltage = vm * xp.exp(1j * va)
        power = voltage * (y @ voltage).conj()
        va[pidx] += active_solve((p_target - power.real[pidx]) / vm[pidx])
        voltage = vm * xp.exp(1j * va)
        power = voltage * (y @ voltage).conj()
        vm[qidx] += reactive_solve((q_target - power.imag[qidx]) / vm[qidx])
        if step % 8 == 0:
            voltage = vm * xp.exp(1j * va)
            power = voltage * (y @ voltage).conj()
            p_error = xp.abs(p_target - power.real[pidx]).max()
            q_error = xp.abs(q_target - power.imag[qidx]).max() if qidx.size else 0.
            if float(xp.maximum(p_error, q_error)) < 1e-9:
                break
    return (vm * xp.exp(1j * va)).T, step


def compressed_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def cuda_factor(stack, matrix, count, cp, csr_matrix, direct_solver):
    if not matrix.shape[0]:
        return lambda rhs: rhs
    lhs = matrix.tocsr()
    lhs.sum_duplicates()
    lhs.sort_indices()
    # Use a vector for a single RHS so cuDSS can reuse the original strides.
    shape = (lhs.shape[0],) if count == 1 else (lhs.shape[0], count)
    rhs = cp.empty(shape, dtype=cp.float64, order="F")
    solver = stack.enter_context(direct_solver(csr_matrix(lhs), rhs))
    solver.plan()
    solver.factorize()

    def solve_rhs(rhs):
        operand = cp.ascontiguousarray(rhs[:, 0]) if count == 1 else cp.asfortranarray(rhs)
        solver.reset_operands(b=operand)
        solution = solver.solve()
        return solution[:, None] if count == 1 else solution

    return solve_rhs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, help="Use the first N profiles in the reference.")
    parser.add_argument("--backend", choices=("scipy", "cudss", "tpu-hybrid"), default="scipy")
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
    case = json.loads((root / "network.json").read_text())
    fixed_hvdc = "fixed_dc_links" in case
    net = Network.read(case, allow_islands=fixed_hvdc)
    if (not net.connected and not fixed_hvdc) or net.bus.tolist() != metadata["ordered_bus_ids"]:
        raise ValueError("Julia and Python bus IDs or connectivity differ")
    all_profiles = np.asarray(json.loads((root / "profiles.json").read_text()))
    count = len(all_profiles) if args.batch_size is None else args.batch_size
    if not 1 <= count <= len(all_profiles):
        parser.error("batch-size must select at least one and at most all reference profiles")
    profiles = all_profiles[:count]
    p = (net.p + net.fixed_load.real)[:, None] * profiles[:, 0] - net.fixed_load.real[:, None]
    q = (net.q + net.fixed_load.imag)[:, None] * profiles[:, 1] - net.fixed_load.imag[:, None]
    ref = np.memmap(root / "julia_v.f64", mode="r", dtype="<f8",
                    shape=(len(all_profiles), 2, len(net.bus)))[:count]
    times, device = [], {}
    with threadpool_limits(limits=1, user_api="blas"), ExitStack() as stack:
        begin = perf_counter()
        active, reactive = net.decoupled_matrices(sparse=True)
        inputs = net.pvpq, net.pq, net.va, net.vm, p, q
        storage = dict(sparse_input_bytes=sum(map(compressed_bytes, (net.y, active, reactive))))
        if args.backend == "cudss":
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            from nvmath.sparse.advanced import DirectSolver

            xp, to_host = cp, cp.asnumpy
            y = csr_matrix(net.y)
            inputs = tuple(map(cp.asarray, inputs))
            active_solve = cuda_factor(stack, active, count, cp, csr_matrix, DirectSolver)
            reactive_solve = cuda_factor(stack, reactive, count, cp, csr_matrix, DirectSolver)
            cp.cuda.get_current_stream().synchronize()
            device = dict(
                gpu_model=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                cuda_driver_version=cp.cuda.runtime.driverGetVersion(),
                cuda_runtime_version=cp.cuda.runtime.runtimeGetVersion(),
            )
        else:
            xp, to_host, y = np, np.asarray, net.y
            active_lu, reactive_lu = map(splu, (active, reactive))
            active_solve, reactive_solve = active_lu.solve, reactive_lu.solve
        if args.backend == "tpu-hybrid":
            import jax
            import tpu_sparse_hybrid as hybrid

            accelerator = jax.devices("tpu")[0]
            device = dict(tpu_model=accelerator.device_kind, jax=jax.__version__)
            y = hybrid.device_admittance(net, accelerator)
            indices = tuple(jax.device_put(a.astype(np.int32), accelerator) for a in inputs[:2])
            jax.block_until_ready((y, indices))
        setup = perf_counter() - begin
        for _ in range(args.repeats):
            begin = perf_counter()
            if args.backend == "tpu-hybrid":
                voltage, iterations = hybrid.solve(
                    net, y, indices, p, q, active_solve, reactive_solve, accelerator,
                )
            else:
                voltage, iterations = solve(xp, y, *inputs, active_solve, reactive_solve)
                voltage = to_host(voltage)
            times.append(perf_counter() - begin)
        if args.backend != "cudss":
            storage["superlu_factor_bytes"] = sum(
                compressed_bytes(matrix)
                for lu in (active_lu, reactive_lu)
                for matrix in (lu.L, lu.U)
            )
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
    backend = {
        "scipy": "SciPy sparse FP64 CPU", "cudss": "cuDSS sparse FP64 CUDA",
        "tpu-hybrid": "JAX sparse FP32 TPU residuals / SciPy FP64 host factors",
    }[args.backend]
    report = dict(grid=root.name, backend=backend, cpu_model=cpu_model,
                  logical_cpus=os.cpu_count(), blas_threads=1, buses=len(net.bus),
                  branches=len(net.branch), profiles=count, iterations=iterations,
                  setup_s=setup, solve_s=times, median_s=median(times),
                  julia=metadata["julia"], powermodels=metadata["powermodels"],
                  sha256=metadata["sha256"], **device, **storage, **metrics)
    if fixed_hvdc:
        report["ac_reference_buses"] = net.bus[net.slack].reshape(-1).tolist()
        report["fixed_hvdc_links"] = sum(bool(link["br_status"]) for link in case["fixed_dc_links"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{root.name}: {metrics['valid']}/{count} pass; median {report['median_s']:.3f} s")
    if metrics["valid"] != count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
