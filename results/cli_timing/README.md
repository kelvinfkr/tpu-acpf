# Large-grid CLI timing

The test cases are connected subgrids of ACTIVSg70k and the full synthetic network. Each timing below uses eight operating points, with identical network and profile SHA-256 hashes across the implementations compared on that row. Each reported solution passed the PowerModels reference checks.

## Same host

The NVIDIA L4 and the host Intel Xeon CPU tested the same 32,000-bus, 41,929-branch case.

| Solver | Topology prep (s) | Single-point solve (s) | Eight-point batch (s) |
| --- | ---: | ---: | ---: |
| JAX, NVIDIA L4 | 79.148 | 6.806 | 15.719 |
| SciPy sparse FP64, host CPU | 0.134 | 0.177 | 1.357 |

The accelerator medians use three synchronized warm runs. JAX compilation took 0.927 s for the single-point shape and 2.351 s for the eight-point shape. SciPy timings use three solves with reusable sparse factors and one BLAS thread. The GPU uses dense device matrices and fixed refinement stages. SciPy uses sparse triangular solves and checks the residual every eight iterations. Both implementations passed the same validation thresholds for voltage, angle, terminal flows, slack injection and power mismatch. [Timing and hashes](32000_l4.json) · [Per-profile comparisons](32000_l4_profiles.csv)

## CPU scaling

Julia PowerModels and SciPy sparse FP64 timings use a local Intel Xeon Platinum 8573C host. The Julia column is the sum of eight sequential warm profile times. SciPy's is the median of three eight-profile solves, with topology preparation timed separately.

| Energized buses | In-service branches | Valid | Julia serial (s) | SciPy sparse batch (s) |
| --- | ---: | ---: | ---: | ---: |
| [30,000](30000_local_cpu.json) | 39,284 | 8 / 8 | 14.019 | 0.958 |
| [32,000](32000_local_cpu.json) | 41,929 | 8 / 8 | 17.092 | 1.048 |
| [40,000](40000_local_cpu.json) | 52,272 | 8 / 8 | 22.833 | 1.322 |
| [63,109](63109_local_cpu.json) | 80,000 | 8 / 8 | 40.133 | 2.288 |
| [70,000](70000_local_cpu.json) | 88,207 | 8 / 8 | 41.069 | 2.436 |

## Matched 30,000-bus TPU and T4 runs

The earlier single-v5e and Tesla T4 reports used the same 30,000-bus, 39,284-branch network and the same first eight profiles of its 32-profile reference sweep. The v5e report retains the source reference hashes so the exact T4 input and reference can be identified. These runs used different hosts and JAX versions.

| Accelerator | Topology prep (s) | Eight-point compilation (s) | Eight-point warm solve (s) |
| --- | ---: | ---: | ---: |
| [TPU v5e](../subgrids/activsg70k_subgrid_30000_v5e.json) | 36.147 | 5.224 | 5.206 |
| [Tesla T4](../subgrids/activsg70k_subgrid_30000_t4_b8.json) | 124.709 | 1.526 | 10.732 |

Both devices passed all eight comparisons. The v5e completed the warm batch in about half the time of the T4 for this case. The updated local CPU measurements above used those same eight profiles and reproduced the v5e reference hashes. The new v5e and v6e CLI requests for larger cases returned HTTP 503 during allocation.

## CLI reproduction

Generate a case and Julia reference using the [connected subgrid commands](../../docs/subgrid_benchmark.md). Run both solvers on the same case directory. The accelerator runner times compilation and warmed execution separately. The sparse runner accepts `--batch-size` to time the same reference prefix.

```bash
grid=activsg70k_subgrid_32000
XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS=--xla_gpu_autotune_level=0 \
python benchmarks/scale_benchmark.py --work work/subgrids --out runs/l4 \
    --grid "$grid" --batches 1 8 --modes refined --require-backend gpu
python benchmarks/sparse_cpu_check.py "work/subgrids/$grid" \
    --batch-size 8 --out runs/l4_host_cpu.json
```
