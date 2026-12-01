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

## TPU and CPU on the same Kaggle host

Kaggle run version 1 (1 December 2026) exposed eight TPU v5e devices (JAX device kind `TPU v5 lite`). The benchmark selected device 0 with JAX 0.11.0. The hybrid solver evaluated sparse AC residual corrections on the TPU and used FP64 sparse LU factors and triangular solves on the AMD EPYC 7B13 host. Both paths limited BLAS to one thread.

| Solver | Profiles | Validated | Setup (s) | First solve (s) | Warm median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [TPU v5e + host CPU](../results/syntheticusa/kaggle_tpu_v1/syntheticusa_tpu-hybrid_1.json) | 1 | 1/1 | 10.196 | 4.518 | 2.830 |
| [SciPy FP64 on the host CPU](../results/syntheticusa/kaggle_tpu_v1/syntheticusa_scipy_1.json) | 1 | 1/1 | 0.231 | 0.299 | 0.287 |
| [TPU v5e + host CPU](../results/syntheticusa/kaggle_tpu_v1/syntheticusa_tpu-hybrid_8.json) | 8 | 8/8 | 11.195 | 33.369 | 3.722 |
| [SciPy FP64 on the host CPU](../results/syntheticusa/kaggle_tpu_v1/syntheticusa_scipy_8.json) | 8 | 8/8 | 0.228 | 2.569 | 2.595 |

First-solve times exclude setup and include on-demand compilation for the TPU path. Warm medians exclude the first solve and use four TPU or three CPU repeats. Each repeat uses the same initialization and reuses the prepared matrices and factors. The hybrid path took 9.86× the SciPy time at one profile and 1.43× at eight. For the eight-profile TPU run the largest voltage-magnitude difference from Julia was 5.47 × 10⁻¹¹ p.u. and the largest nodal mismatch was 4.30 × 10⁻⁹ p.u. The GPU results above use a separate Colab host and its own CPU baseline. [Device probe](../results/syntheticusa/kaggle_tpu_v1/hardware.json) · [Process wall times and solve medians](../results/syntheticusa/kaggle_tpu_v1/runtime.json)

The archived reports use the sparse benchmark source at [f84e250](https://github.com/kelvinfkr/tpu-acpf/commit/f84e2506e10cf02e6d343b542770033114a4ee37). Check the device, timing records and reference fingerprints from a checkout with Python 3.11 or later.

```bash
python benchmarks/check_syntheticusa_tpu.py results/syntheticusa/kaggle_tpu_v1 \
  results/syntheticusa/julia.json
```

## Reproduce

Run from the repository root after installing the benchmark dependencies. The source case has SHA-256 `bfd143b5dd77d3354a0806f947d510fa51a26da3f2f36d477da4be20472b309d`.

```bash
case_dir=work/syntheticusa
mkdir -p "$case_dir"
curl -fL https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_SyntheticUSA.m \
  -o "$case_dir/case_SyntheticUSA.m"
printf '%s  %s\n' bfd143b5dd77d3354a0806f947d510fa51a26da3f2f36d477da4be20472b309d \
  "$case_dir/case_SyntheticUSA.m" | sha256sum -c -
cp results/syntheticusa/profiles.json "$case_dir/"
julia --project=julia julia/scale_reference.jl --fixed-hvdc "$case_dir"
python benchmarks/sparse_cpu_check.py "$case_dir" --batch-size 8 \
  --out runs/syntheticusa_cpu_b8.json
```

On a CUDA 12 system with CuPy and `nvmath-python[cu12]==1.0.1`, pass `--backend cudss` to run the same benchmark on one GPU.

On a Python 3.12 TPU runtime with JAX 0.11.0 and its TPU backend installed, run both paths and verify the new reports against the Julia reference generated above.

```bash
python benchmarks/run_syntheticusa_tpu.py "$case_dir" --out runs/syntheticusa_tpu
python benchmarks/check_syntheticusa_tpu.py runs/syntheticusa_tpu \
  "$case_dir/julia_timing.json"
```
