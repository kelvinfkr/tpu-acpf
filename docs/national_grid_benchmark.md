# Continental U.S. AC power-flow benchmark

MATPOWER 8.1 SyntheticUSA (ACTIVSg82k) covers the 48 contiguous U.S. states and Washington, D.C. The benchmark includes all 82,000 buses, 104,121 in-service AC branches and nine HVDC links. The model has 812.685 GW of nominal active demand. It was developed by Texas A&M University as a synthetic transmission test case. [Dataset](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg82k/) · [Model construction](https://doi.org/10.1109/TPWRS.2016.2616385) · [Power-flow convergence](https://doi.org/10.1109/TPWRS.2018.2813525)

The Eastern (70,000 buses), Western (10,000 buses) and Texas (2,000 buses) AC systems each retain a reference angle. The published HVDC terminal active and reactive powers enter the respective AC bus balances as fixed injections, including the given difference between sending and receiving active power. The eight profiles scale ordinary load and scheduled generation while holding the HVDC setpoints fixed. Both solvers receive the same network and profiles.

| Solver on the same Colab host | Batch | Verified | Setup (s) | Median solve (s) |
| --- | ---: | ---: | ---: | ---: |
| [SciPy sparse FP64, host Xeon CPU](../results/syntheticusa/l4_host_cpu_b1.json) | 1 | 1/1 | 0.374 | 0.455 |
| [cuDSS sparse FP64, NVIDIA L4](../results/syntheticusa/l4_b1.json) | 1 | 1/1 | 1.954 | 0.025 |
| [SciPy sparse FP64, host Xeon CPU](../results/syntheticusa/l4_host_cpu_b8.json) | 8 | 8/8 | 0.376 | 4.655 |
| [cuDSS sparse FP64, NVIDIA L4](../results/syntheticusa/l4_b8.json) | 8 | 8/8 | 1.845 | 0.155 |

The medians use three solves with reusable sparse factors. GPU solve time includes the final host transfer. From matrix setup through the first eight-profile solve, the L4 took 2.066 s. During that run the sampled `nvidia-smi` peak was 488 MiB. The eight-profile solve was 30.0× faster than the host CPU solve after setup. [Runtime and sampled GPU memory](../results/syntheticusa/l4_runtime.json)

The Julia PowerModels reference took 56.272 s for eight warm serial solves on a separate Xeon Platinum 8573C host. SciPy solved the eight-profile batch on that host in a median of 4.126 s. The benchmark verifies bus voltage magnitudes and angles, terminal branch powers, reference-bus injections and nodal active and reactive mismatches under the prescribed HVDC schedule. The eight-profile L4 run's maximum voltage-magnitude difference was 2.85 × 10⁻¹² p.u. and its maximum nodal mismatch was 2.95 × 10⁻¹¹ p.u. [Julia reference](../results/syntheticusa/julia.json) · [Local CPU baseline](../results/syntheticusa/cpu_b8.json)

## Reproduce

Run from the repository root after installing the benchmark dependencies. The source case has SHA-256 `bfd143b5dd77d3354a0806f947d510fa51a26da3f2f36d477da4be20472b309d`.

```bash
case_dir=work/syntheticusa
mkdir -p "$case_dir"
curl -fL https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_SyntheticUSA.m \
  -o "$case_dir/case_SyntheticUSA.m"
cp results/syntheticusa/profiles.json "$case_dir/"
julia --project=julia julia/scale_reference.jl --fixed-hvdc "$case_dir"
python benchmarks/sparse_cpu_check.py "$case_dir" --batch-size 8 \
  --out runs/syntheticusa_cpu_b8.json
```

On a CUDA 12 system with CuPy and `nvmath-python[cu12]==1.0.1`, pass `--backend cudss` to run the same benchmark on one GPU.

The experimental `--backend tpu-hybrid` path uses JAX for the sparse AC power mismatch updates and the host CPU for the FP64 sparse triangular solves. On a TPU runtime, it requires a JAX TPU device. The hybrid numerical path passed the same eight Julia comparisons using the JAX CPU device during development.
