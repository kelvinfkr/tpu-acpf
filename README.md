# TPU-ACPF

TPU-ACPF solves balanced, steady-state AC power flow for batches of operating points. It reuses the network matrices across a batch, updates voltages in FP32 on a TPU or a CUDA GPU and evaluates the nonlinear AC residual in FP64 on the host. A user can supply a new network or change the injections on a prepared one.

Maintained by **Kairui Feng** · Shanghai Innovation Institute (SII) · Tongji University

<p>
  <a href="https://www.sii.edu.cn/yw/"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.sii.edu.cn/_upload/tpl/00/09/9/template9/images/logo_w.svg">
    <img src="https://www.sii.edu.cn/_upload/tpl/00/09/9/template9/images/logo.svg" height="42" alt="Shanghai Innovation Institute">
  </picture></a>
  &nbsp;&nbsp;
  <a href="https://www.tongji.edu.cn/xxgk1/xxbs1.htm"><img src="https://www.tongji.edu.cn/images/logo.png" height="42" alt="Tongji University"></a>
</p>

[Colab notebook](https://colab.research.google.com/github/kelvinfkr/tpu-acpf/blob/main/notebooks/TPU_ACPF.ipynb) · [Downloadable notebook](notebooks/TPU_ACPF.ipynb) · [Software citation](CITATION.cff)

## See it run

![Animated IEEE 14-bus AC power flow under a branch outage](docs/gallery/branch_outage.gif)

The IEEE 14-bus animation opens branch 2–4 from 08:00 to 19:00 under a synthetic daily demand profile. Bus color shows voltage magnitude and line width shows active flow. Each frame is a separate steady-state solution. The right panels track demand and minimum voltage with the intact network as a matched reference. [Static frame](docs/gallery/branch_outage.png) · [48 operating points](results/demo_ieee14.csv)

[![Terminal output from a real CPU AC batch](docs/gallery/terminal_demo.png)](docs/gallery/terminal_demo.mp4)

The command-line recording solves 1,024 operating points on the 300-bus case. The CPU run took **3.412 s** for the first batch including JAX compilation and **1.262 s** per batch at the warm median. The full command reached its final output in **9.28 s**, including three warm runs. All 1,024 points converged. [Play the recording](docs/gallery/terminal_demo.mp4) · [Actual command and output](docs/gallery/terminal_run.txt)

```bash
python -u benchmarks/demo_batch.py --case case300 --batch 1024 --require-backend cpu
```

See the [gallery notes](docs/gallery/README.md) to regenerate the figures and recording.

## First solve

With Python 3.11 or later, run `python -m pip install -e '.[bench]'` from a checkout. The example runs on a CPU or on a TPU runtime with TPU-enabled JAX. The notebook includes the code and the electrical test case. A reader with repository access can also download the notebook and upload it directly to Colab.

```python
from benchmarks.prepare import base_case
from tpu_acpf import PowerFlow

solver = PowerFlow(base_case("case14"))
loading = [0.95, 1.00, 1.05]
result = solver.solve(
    p=[solver.base_p * scale for scale in loading],
    q=[solver.base_q * scale for scale in loading],
)
print(result.converged, result.max_mismatch_pu)
print(solver.bus_ids, abs(result.voltage[1]))
print(solver.branch_ids, solver.branch_flows(result.voltage[1]))
```

Pass a single-network PowerModels dictionary to `PowerFlow(data)`. Use per-unit injections (generation minus load), angles in radians and normalized transformer taps. Rows of `p` and `q` are operating points. Columns follow the sorted external IDs in `solver.bus_ids`. The solver fixes the reference phasor and PV voltage magnitudes. It solves for non-reference angles and PQ magnitudes. Voltage targets and initial angles come from the case. Branch powers are terminal injections in the order P-from, Q-from, P-to, Q-to, on the case MVA base.

Each batch uses one connected topology with fixed bus types. Prepare a new `PowerFlow` when branch status, taps, shunts or voltage setpoints change. A network split into islands requires separate reference buses and solves. The returned residual and convergence flag identify difficult operating points. Reactive-limit switching, protection and redispatch require an outer model. Dense device matrices use memory proportional to the square of the bus count.

## Comparison with Julia PowerModels

In a paired synthetic-grid test we opened branch 1893 and compared the voltages with that branch in service at each of 1,024 matched operating points. Both implementations returned the AC solutions and computed each pair’s largest absolute change in voltage magnitude across 1,910 energized buses.

| Measured quantity | Result |
| --- | ---: |
| AC solves, all validated | 2,048 |
| One Colab TPU v5e, warm median | 1.313 s |
| Julia PowerModels 0.21.5, 12 CPU threads on the same host, warm median | 38.444 s |
| Julia time / TPU time | 29.28× |
| TPU preparation for both topologies | 0.318 s |
| First TPU evaluation, including compilation | 22.285 s |
| Largest difference from Julia in the per-pair voltage-change statistic | 6.97 × 10⁻¹³ p.u. |

Warm medians use three runs. The speed ratio applies to this batch of two topologies and includes the host residuals and the voltage comparison. Batch size, topology, CPU baseline and device affect the ratio. [TPU timings](results/paired_line/tpu.json) · [Julia timings](results/paired_line/julia12.json) · [1,024 paired values](results/paired_line/paired_states.csv)

The conventional suite covers IEEE 14, 30 and 118 buses and the synthetic Texas case. It varies loading, dispatch, reactive demand, PV setpoints, PV/PQ assignments, transformer taps and phase shifts, shunts, initialization and connected branch contingencies. The refined solver passed all 84 connected snapshots against Julia. Both codes identified four deliberately disconnected inputs. The largest bus-voltage magnitude difference was 3.03 × 10⁻¹² p.u. or less, and the largest terminal reactive-flow difference was below 5.69 × 10⁻⁸ MVAr. [Per-scenario comparisons](results/tpu_v5e/scenarios.csv) · [Tolerances and worst cases](results/tpu_v5e/summary.json)

The five additional cases were run on JAX CPU and independently compared with Julia PowerModels 0.21.5. All 104 connected snapshots passed and both implementations identified the five deliberately disconnected inputs. The IEEE 9-bus network has one independent cycle, so its connected N-2 scenario is omitted. The other cases include both N-1 and N-2 snapshots.

| Additional case | Passing connected snapshots | Disconnected inputs | Worst voltage-magnitude difference vs Julia (p.u.) |
| --- | ---: | ---: | ---: |
| 9-bus | 20 / 20 | 1 | 5.85 × 10⁻¹² |
| IEEE RTS 24-bus | 21 / 21 | 1 | 3.08 × 10⁻¹² |
| New England 39-bus | 21 / 21 | 1 | 7.46 × 10⁻¹³ |
| 57-bus | 21 / 21 | 1 | 6.11 × 10⁻¹¹ |
| 300-bus | 21 / 21 | 1 | 6.13 × 10⁻¹² |

![Voltage magnitude differences across nine cases compared with Julia PowerModels](docs/gallery/validation.png)

[Per-scenario data for the five new cases](results/cpu_additional/scenarios.csv) · [Runtime, tolerances and maxima](results/cpu_additional/summary.json)

![Validated TPU solves per second versus batch size for six topologies](docs/gallery/throughput.png)

The original six-topology sweep on one TPU v5e is shown below. The larger 30,000-bus retest follows in [Larger connected subgrids](#larger-connected-subgrids). Smaller batch sizes, compilation time, memory, reference timings, alternative solver modes and errors are in the timing file. The six largest batches cover 1,536 distinct topology–operating-point combinations. [Full timings](results/scaling/timings.csv) · [Case sources](data/README.md)

| Electrical test case | Energized buses | Passing / tested | Warm time, s |
| --- | ---: | ---: | ---: |
| ACTIVSg2000 | 1,910 | 1,024 / 1,024 | 0.660 |
| ACTIVSg2000 with one branch open | 1,910 | 64 / 64 | 0.049 |
| PEGASE 9241 | 9,241 | 128 / 128 | 0.746 |
| ACTIVSg10k | 10,000 | 128 / 128 | 0.826 |
| PEGASE 13659 | 13,659 | 128 / 128 | 1.405 |
| ACTIVSg25k | 25,000 | 64 / 64 | 3.834 |

## Reproduce the comparisons

The Colab notebook starts with the 14-bus example and has a menu for all nine conventional cases. Its optional paired benchmark generates the inputs, computes Julia reference solutions, runs both timers and checks each paired voltage change. Use a TPU runtime for that timing. Select the full 1,024-state experiment to reproduce the table. [Open the notebook](notebooks/TPU_ACPF.ipynb)

On a local installation with Julia 1.10.14, run the conventional suite from the repository root. Each input is hashed and consumed by both implementations. Results include voltage magnitudes and angles, branch-terminal P and Q, slack injections and AC mismatch. `--require-platform cpu` runs the same checks on JAX CPU.

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python benchmarks/prepare.py --work work/conventional
julia --project=julia julia/reference.jl work/conventional
python benchmarks/compare.py --work work/conventional --out runs/conventional --modes refined --require-platform tpu
```

To run the five additional cases, use the same Julia reference step after preparing the inputs below. The reported comparison used `--require-platform cpu`.

```bash
python benchmarks/prepare.py --work work/additional --cases case9 case24_ieee_rts case39 case57 case300
julia --project=julia julia/reference.jl work/additional
python benchmarks/compare.py --work work/additional --out runs/additional --modes refined --require-platform cpu
```

The large-grid commands below run the 25,000-bus case. Select a different grid with `--grids` and `--grid`. MATPOWER case downloads are verified by SHA-256. Julia reference voltages are generated before device timing.

```bash
python benchmarks/scale_inputs.py --work work/scale --grids activsg25k
julia -t4 --project=julia julia/scale_reference.jl work/scale/activsg25k
python benchmarks/scale_benchmark.py --work work/scale --grid activsg25k --out runs/scale --modes refined --require-backend tpu
```

## NVIDIA GPU

Install the CUDA extra on a Linux NVIDIA host. The GPU and TPU entry points use the same JAX solver and host-side FP64 residual checks. The backend flag requires an actual GPU.

```bash
python -m pip install -e '.[bench,cuda12]'
python -u benchmarks/demo_batch.py --case case300 --batch 1024 --require-backend gpu
```

On a Colab NVIDIA Tesla T4, the 300-bus demonstration converged at all 1,024 operating points. The warm median was 0.222 s, the first batch including compilation took 2.038 s, and the maximum AC residual was 2.18 × 10⁻¹² p.u. [T4 command output](results/subgrids/case300_t4.txt)

For the notebook, select a GPU runtime in Colab and set `PLATFORM = "gpu"` before running the first cell. The notebook uses Colab’s installed CUDA JAX plugin and installs the CUDA 12 plugin on runtimes that lack one. See the [JAX CUDA installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu) for driver requirements.

## Larger connected subgrids

The larger benchmark extracts connected 30,000-, 32,000- or 36,000-bus subgrids of ACTIVSg70k. The extraction replaces each removed branch with a constant complex load at its retained terminal, calibrated from the published network’s base voltages. The resulting topology, injections and bus order are shared by Julia and JAX. Set `SUBGRID_BUSES` in the Colab notebook or use the [reproduction commands](docs/subgrid_benchmark.md).

On one TPU v5e, the 30,000-bus subgrid with 39,284 branches passed Julia PowerModels validation at **all eight operating points**. The warm median was **5.206 s** for eight points and **2.023 s** for one. Topology preparation took 36.15 s. Device memory peaked at **12.94 GiB** against a 15.75 GiB limit. The largest voltage-magnitude difference across the eight points was **4.48 × 10⁻¹² p.u.** [TPU v5e report](results/subgrids/activsg70k_subgrid_30000_v5e.json) · [Per-profile validation](results/subgrids/activsg70k_subgrid_30000_v5e_profiles.csv)

On a single Tesla T4, the 30,000-bus subgrid with 39,284 branches passed the Julia comparison for all eight operating points in the batch. The warm median was **10.732 s** and the maximum voltage-magnitude difference was **4.32 × 10⁻¹² p.u.** The one-point run took 5.791 s. Dense topology preparation took about 124 s on the Colab host. [T4 eight-point report](results/subgrids/activsg70k_subgrid_30000_t4_b8.json) · [T4 one-point report](results/subgrids/activsg70k_subgrid_30000_t4_b1.json)

On one NVIDIA L4, the 36,000-bus subgrid with 47,237 branches passed the Julia comparison for one operating point in **8.643 s** after warm-up. The eight-point run reached the memory limit during execution. [L4 36,000-bus report](results/subgrids/activsg70k_subgrid_36000_l4.json)

The sparse FP64 CPU solver also passed all eight Julia comparisons on a subgrid with exactly **80,000 in-service branches** and 63,109 buses, with a warm median of **2.207 s** for the batch. [80,000-branch report](results/subgrids/activsg70k_subgrid_63109_cpu_sparse.json)

The full ACTIVSg70k case was also run using a sparse FP64 CPU solver. All eight operating points passed Julia comparison on the connected 70,000-bus network with 88,207 energized branches. The median for the eight-point batch was **2.293 s** and the largest voltage-magnitude difference was **9.54 × 10⁻¹² p.u.** The 36,000-bus subgrid passed all 32 CPU comparisons. [Full-network record](results/subgrids/activsg70k_cpu_sparse.json) · [Subgrid record](results/subgrids/activsg70k_subgrid_36000_cpu_sparse.json)

The CLI timing comparison includes a matched 32,000-bus run on NVIDIA L4 and its host CPU, as well as CPU scaling through 88,207 branches. [Large-grid CLI timing](results/cli_timing/README.md)

## Continental U.S. benchmark

The SyntheticUSA case includes **82,000 buses**, 104,121 AC branches, and nine HVDC ties across the Eastern, Western and Texas interconnections. The sparse solver retains each interconnection's reference angle and the published HVDC terminal setpoints. One NVIDIA L4 solved eight operating points in **0.155 s** after setup, compared with **4.655 s** on its host CPU. All eight passed the Julia PowerModels checks. [Results and reproduction commands](docs/national_grid_benchmark.md)

On Kaggle, a single TPU v5e with FP64 sparse triangular solves on the host CPU also passed the Julia checks for both batch sizes. Eight operating points took **3.722 s** at the warm median, versus **2.595 s** for SciPy on the same host. The first solves took 33.369 s and 2.569 s, respectively, excluding setup. [TPU and CPU timing, raw results and reproduction commands](docs/national_grid_benchmark.md#tpu-and-cpu-on-the-same-kaggle-host)

## Citation

Feng, K., & TPU-ACPF contributors. *TPU-ACPF: Batched AC power flow on tensor processing units*. Version 0.1.0 (2026). Include the Git commit used for the calculation. [GitHub repository](https://github.com/kelvinfkr/tpu-acpf) · [CITATION.cff](CITATION.cff)

## License

The original TPU-ACPF software is available under the [MIT License](LICENSE). [Third-party case attribution and terms](data/README.md)
