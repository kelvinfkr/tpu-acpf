"""Time an end-to-end repeated AC batch through the public Python interface."""

import argparse
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="case118")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--require-backend", choices=("cpu", "gpu", "tpu"))
    args = parser.parse_args()
    if args.batch < 1 or args.repeats < 1:
        parser.error("--batch and --repeats must be positive")
    print("Loading JAX and reading the network...", flush=True)
    start = perf_counter()

    import jax
    import numpy as np

    from tpu_acpf import PowerFlow
    from prepare import CASES, base_case

    if args.case not in CASES:
        parser.error(f"--case must be one of {', '.join(CASES)}")
    device = jax.devices()[0]
    if args.require_backend and args.require_backend != device.platform:
        raise RuntimeError(f"Requested {args.require_backend}, got {device.platform}")
    data = base_case(args.case)
    print(f"JAX {jax.__version__} | {device.device_kind} ({device.platform}) | {perf_counter()-start:.3f} s")
    print(f"{args.case}: {len(data['bus']):,} buses | {args.batch:,} operating points")
    start = perf_counter()
    solver = PowerFlow(data)
    print(f"Topology prepared in {perf_counter()-start:.3f} s")
    rng = np.random.default_rng(7226)
    p = rng.uniform(0.96, 1.04, (args.batch, 1)) * solver.base_p
    q = rng.uniform(0.95, 1.05, (args.batch, 1)) * solver.base_q

    def timed_solve():
        start = perf_counter()
        result = solver.solve(p, q)
        elapsed = perf_counter() - start
        converged = int(result.converged.sum())
        if converged != args.batch:
            raise RuntimeError(f"Only {converged}/{args.batch} met the AC residual tolerance.")
        return result, elapsed

    print("First AC batch (includes JAX compilation)...", flush=True)
    _, first = timed_solve()
    print(f"First batch: {first:.3f} s")
    times = []
    for rep in range(1, args.repeats + 1):
        result, elapsed = timed_solve()
        times.append(elapsed)
        print(f"Warm run {rep}: {elapsed:.3f} s", flush=True)
    typical = median(times)
    print(f"Warm median: {typical:.3f} s | {args.batch/typical:,.0f} solves/s")
    print(f"Converged: {args.batch:,}/{args.batch:,} | Max AC mismatch: {result.max_mismatch_pu.max():.2e} p.u.")


if __name__ == "__main__":
    main()
