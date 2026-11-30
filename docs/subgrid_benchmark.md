# Connected subgrids of ACTIVSg70k

The generator uses the 70,000-bus synthetic power system from MATPOWER 8.1. It walks the graph breadth-first from the reference bus and takes the requested number of energized buses, keeping all branches whose terminals both lie inside the selected subgrid. Each branch that crosses the boundary is replaced by a fixed complex load representing the original branch's terminal power at the published base voltages. The load can be negative for an importing bus. This benchmark uses steady-state AC snapshots with fixed bus types.

The original case is distributed under CC BY 4.0 and was developed by A. B. Birchfield, T. Xu, K. M. Gegner, K. S. Shetye and T. J. Overbye. [Case source](https://github.com/MATPOWER/matpower/blob/8.1/data/case_ACTIVSg70k.m) · [Dataset](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg70k/) · [Grid structural validation](https://doi.org/10.1109/TPWRS.2016.2616385) · [Power flow convergence](https://doi.org/10.1109/TPWRS.2018.2813525)

The reference run completed all 32 operating points for each of the three subgrids. [Julia versions, inputs and checksums](../results/subgrids/julia_reference.json)

## Reproduce locally

Install the Python dependencies and Julia 1.10.14, then run from the repository root. The generator checks the source SHA-256. The benchmark checks the network, profile and Julia solution file hashes against the reference metadata.

```bash
mkdir -p work/activsg70k
curl -fL https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_ACTIVSg70k.m \
    -o work/activsg70k/case_ACTIVSg70k.m
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
julia --project=julia -e 'include(ARGS[1]); loadcase(ARGS[2])' \
    julia/scale_reference.jl work/activsg70k
python benchmarks/subgrid_inputs.py --source work/activsg70k --work work/subgrids \
    --sizes 30000 --batches 1 8
julia --project=julia julia/scale_reference.jl work/subgrids/activsg70k_subgrid_30000
python benchmarks/scale_benchmark.py --work work/subgrids --out runs/subgrids \
    --grid activsg70k_subgrid_30000 --modes refined --require-backend tpu
```

Use `--require-backend gpu` with a CUDA-enabled JAX installation. The archived 30,000-bus T4 run used `XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false`. Its 8-point batch hit the GPU memory limit during XLA autotuning. Device memory depends on the grid size, number of PQ buses and batch size. The refined solver allocates dense update matrices on the device.


## Sparse CPU comparison on the full network

The SciPy comparison reuses sparse LU factors and calculates the nonlinear residual in FP64. It checks voltage, angle, terminal power, slack injection and residual against Julia using the same thresholds as the accelerator benchmark.

After downloading and normalizing the source above, generate the full 32-profile sequence with `--batches 1 8 32`, then copy its first eight rows into the normalized source directory. Use those profiles for both solvers.

```bash
python -c 'import json,pathlib; p=pathlib.Path("work/subgrids/activsg70k_subgrid_30000/profiles.json"); pathlib.Path("work/activsg70k/profiles.json").write_text(json.dumps(json.loads(p.read_text())[:8], separators=(",",":"))+"\n")'
julia --project=julia julia/scale_reference.jl work/activsg70k
python benchmarks/sparse_cpu_check.py work/activsg70k --out runs/activsg70k_cpu_sparse.json
```

Use `--batches 1 8 32` with the subgrid generator to reproduce the archived full-network profiles.
