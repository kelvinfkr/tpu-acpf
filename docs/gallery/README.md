# Figure and video sources

Run from the repository root after installing `python -m pip install -e '.[bench]'`. Install Matplotlib and Pillow for the figures. The recording also uses FFmpeg with libx264 and DejaVu Sans Mono.

```bash
python -m pip install matplotlib pillow
python tools/plot_gallery.py
python tools/record_demo.py
```

The animated IEEE 14-bus example solves both the intact network and the same network with branch 2–4 open at 48 half-hour demand levels. Active and reactive loads scale together while non-reference generation setpoints are held fixed. Both networks converged at all 48 operating points. The plotted opening follows a specified schedule, and the frames show steady states. Bus positions are schematic. The paired voltage statistic and AC residuals are in [the snapshot CSV](../../results/demo_ieee14.csv).

The validation plot uses the `refined` rows in the [original TPU v5e suite](../../results/tpu_v5e/scenarios.csv) and the [additional JAX CPU suite](../../results/cpu_additional/scenarios.csv), both compared with Julia PowerModels. It shows passing connected snapshots, with exact-zero differences placed at 10⁻¹⁶ p.u. for log plotting. The dashed marker is the voltage-magnitude tolerance. See each suite's summary for the other tolerances.

The throughput plot uses the [archived scaling timings](../../results/scaling/timings.csv). The paired time annotation comes from the [TPU](../../results/paired_line/tpu.json) and [Julia](../../results/paired_line/julia12.json) runs on the same Colab host. The terminal video replays the measured output of a separate CPU run at its original pace and holds the final frame for reading. Its [transcript](terminal_run.txt) names the CPU and gives the exact command and timings.
