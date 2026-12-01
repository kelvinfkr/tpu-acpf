"""Run the matched SyntheticUSA sparse TPU and CPU benchmark."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Directory prepared by julia/scale_reference.jl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               JAX_PLATFORMS="tpu", PYTHONUNBUFFERED="1")
    probe = """
import json
import jax

device = jax.devices("tpu")[0]
print(json.dumps(dict(device=device.device_kind, platform=device.platform,
                      device_count=jax.device_count(), jax=jax.__version__,
                      hbm=device.memory_stats())))
"""
    hardware = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    (args.out / "hardware.json").write_text(hardware)

    solver = Path(__file__).with_name("sparse_cpu_check.py")
    results = {}
    for batch in (1, 8):
        for backend, repeats in (("tpu-hybrid", 5), ("scipy", 4)):
            name = f"syntheticusa_{backend}_{batch}"
            target = args.out / f"{name}.json"
            run_env = {**env, "JAX_PLATFORMS": "cpu"} if backend == "scipy" else env
            start = perf_counter()
            subprocess.run(
                [sys.executable, str(solver), str(args.case), "--backend", backend,
                 "--batch-size", str(batch), "--repeats", str(repeats), "--out", str(target)],
                env=run_env, check=True, timeout=360,
            )
            wall = perf_counter() - start
            record = json.loads(target.read_text())
            results[name] = dict(exit_code=0, process_wall_s=wall, valid=record["valid"],
                                 first_s=record["solve_s"][0],
                                 warm_median_s=median(record["solve_s"][1:]))
            (args.out / "runtime.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
