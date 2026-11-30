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
    --sizes 30000 --batches 1 8 32
julia --project=julia julia/scale_reference.jl work/subgrids/activsg70k_subgrid_30000
python benchmarks/scale_benchmark.py --work work/subgrids --out runs/subgrids \
    --grid activsg70k_subgrid_30000 --batches 1 8 --modes refined --require-backend tpu
```

The TPU v5e retest used the first eight profiles of the 32-profile sweep and explicitly required JAX to initialize the TPU backend. Both the one-point and eight-point batches passed Julia comparison. [TPU report](../results/subgrids/activsg70k_subgrid_30000_v5e.json) · [Per-profile comparison](../results/subgrids/activsg70k_subgrid_30000_v5e_profiles.csv)

To reproduce the eight-point T4 run, use a CUDA-enabled JAX installation and the same inputs and Julia reference. The CUDA platform allocator fits the topology matrices on a 15 GiB T4. Turning off GEMM autotuning avoids compiler profiling allocations that exceeded the remaining memory.

```bash
XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS=--xla_gpu_autotune_level=0 \
python benchmarks/scale_benchmark.py --work work/subgrids --out runs/t4 \
    --grid activsg70k_subgrid_30000 --batches 8 --modes refined --require-backend gpu
```

Device memory depends on the grid size, number of PQ buses and batch size. The refined solver allocates dense update matrices on the device.


## Sparse CPU comparison on the full network

The SciPy comparison reuses sparse LU factors and calculates the nonlinear residual in FP64. It checks voltage, angle, terminal power, slack injection and residual against Julia using the same thresholds as the accelerator benchmark.

After downloading and normalizing the source above, generate the full 32-profile sequence with `--batches 1 8 32`, then copy its first eight rows into the normalized source directory. Use those profiles for both solvers.

```bash
python -c 'import json,pathlib; p=pathlib.Path("work/subgrids/activsg70k_subgrid_30000/profiles.json"); pathlib.Path("work/activsg70k/profiles.json").write_text(json.dumps(json.loads(p.read_text())[:8], separators=(",",":"))+"\n")'
julia --project=julia julia/scale_reference.jl work/activsg70k
python benchmarks/sparse_cpu_check.py work/activsg70k --out runs/activsg70k_cpu_sparse.json
```


The same sparse CPU comparison accepts the connected 63,109-bus subgrid with exactly 80,000 in-service branches. Generate it from the normalized source with `--sizes 63109 --batches 1 8`, then run Julia and the sparse comparison on the resulting directory. [80,000-branch reference comparison](../results/subgrids/activsg70k_subgrid_63109_cpu_sparse.json)

In the refined accelerator backend the four dense FP32 matrices occupy `4 * (2*N² + (N-1)² + N_PQ²)` bytes. The 80,000-branch subgrid needs 57.02 GiB for those matrices alone. The full 88,207-branch case needs 70.07 GiB. Compiler and device workspaces add to those figures.
