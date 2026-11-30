"""Render the AC snapshot animation and figures from recorded benchmark data."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.prepare import base_case
from tpu_acpf import PowerFlow

OUT = ROOT / "docs/gallery"
INK = "#142135"
MUTED = "#45576b"
BLUE = "#006781"
ORANGE = "#a74416"
BG = "#f8fafc"
COLORS = ["#006781", "#5a4997", "#a74416", "#167352", "#aa3861", "#556377"]


def read_csv(relative):
    with (ROOT / "results" / relative).open(newline="") as stream:
        return list(csv.DictReader(stream))


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#c2ccd5", "axes.titleweight": "bold",
        "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": BG,
        "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False,
        "axes.spines.right": False, "grid.color": "#dce4eb",
    })


def caption(fig, title, subtitle):
    fig.text(.08, .928, title, fontsize=19, fontweight="bold")
    fig.text(.08, .877, subtitle, fontsize=9.5, color=MUTED)


def voltage_animation():
    data = base_case("case14")
    outage = deepcopy(data)
    outage["branch"]["4"]["br_status"] = 0
    full, opened = PowerFlow(data), PowerFlow(outage)
    hour = np.arange(0, 24, .5)
    load = .87 + .16 * np.exp(-((hour - 10) / 3) ** 2) + .31 * np.exp(-((hour - 17) / 4.2) ** 2)
    peak = (hour >= 8) & (hour < 19)
    bus_ids = full.bus_ids.tolist()
    demands = np.zeros(len(bus_ids), dtype=complex)
    for row in data["load"].values():
        demands[bus_ids.index(row["load_bus"])] += complex(row["pd"], row["qd"])
    demand_shift = (load[:, None] - 1) * demands
    p = full.base_p - demand_shift.real
    q = full.base_q - demand_shift.imag
    intact, trip = full.solve(p, q), opened.solve(p, q)
    if not (intact.converged & trip.converged).all():
        raise RuntimeError("Every plotted operating point requires two converged AC solutions.")
    all_v = np.where(peak[:, None], trip.voltage, intact.voltage)
    min_vm = np.abs(all_v).min(axis=1)
    paired_change = np.max(abs(abs(trip.voltage) - abs(intact.voltage)), axis=1)
    min_intact = abs(intact.voltage).min(axis=1)
    pos = np.array([
        (0, 1.65), (1.25, 2.25), (2.7, 2.25), (2.7, 1.2), (1.25, 1.1),
        (1.2, 0), (3.65, 1.8), (4.75, 1.95), (4.05, .85), (3.85, .12),
        (2.55, .05), (.5, -.75), (1.65, -.75), (3.2, -.65),
    ])
    branch = data["branch"]
    segments = {
        int(key): pos[[bus_ids.index(b["f_bus"]), bus_ids.index(b["t_bus"])]]
        for key, b in branch.items()
    }
    rated_base = float(data["baseMVA"])
    frame_data = []
    frames = []
    norm = Normalize(.99, 1.09)
    fig = plt.figure(figsize=(8.8, 5.45), dpi=96)
    grid = fig.add_gridspec(2, 2, left=.08, right=.91, bottom=.15, top=.77,
                           width_ratios=(2.05, 1), hspace=.55, wspace=.24)
    ax = fig.add_subplot(grid[:, 0])
    demand_ax = fig.add_subplot(grid[0, 1])
    voltage_ax = fig.add_subplot(grid[1, 1])
    cax = fig.add_axes([.12, .086, .34, .019])
    caption(fig, "AC power flow under a branch outage",
            "IEEE 14-bus case · synthetic daily demand · 48 steady-state snapshots")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax,
                 orientation="horizontal", label="Bus voltage magnitude (p.u.)")
    note = [
        Line2D([], [], color=BLUE, lw=2, label="Branch width = |active MW|"),
        Line2D([], [], color=ORANGE, lw=1.8, ls="--", label="Open branch 2–4"),
    ]
    fig.legend(handles=note, loc="upper right", bbox_to_anchor=(.925, .853),
               ncols=2, frameon=False, fontsize=8)
    for i, h in enumerate(hour):
        solver = opened if peak[i] else full
        ids = solver.branch_ids
        flows = solver.branch_flows(all_v[i])
        width = .65 + .037 * np.abs(flows[:, 0]) * rated_base
        frame_data.append((h, load[i], bool(peak[i]), min_vm[i], min_intact[i],
                           paired_change[i], intact.max_mismatch_pu[i], trip.max_mismatch_pu[i]))
        for panel in (ax, demand_ax, voltage_ax):
            panel.clear()
        ax.add_collection(LineCollection([segments[k] for k in ids],
                                         linewidths=width, colors=BLUE, alpha=.72, zorder=1))
        if peak[i]:
            ax.plot(*segments[4].T, color=ORANGE, lw=2.2, ls="--", zorder=2)
        ax.scatter(*pos.T, c=abs(all_v[i]), cmap="viridis", norm=norm, s=210,
                   edgecolor="white", linewidth=1.6, zorder=3)
        for k, (x, y) in enumerate(pos):
            ax.text(x, y + .16, str(bus_ids[k]), ha="center", fontsize=9, weight="bold", zorder=4)
        ax.set(xlim=(-.38, 5.02), ylim=(-1.0, 2.61), aspect="equal")
        ax.axis("off")
        status = "OPEN" if peak[i] else "IN SERVICE"
        ax.set_title(f"{int(h):02d}:{int(round(h % 1 * 60)):02d}   ·   Branch 2–4 {status}",
                     loc="left", fontsize=12, color=ORANGE if peak[i] else BLUE, pad=12)
        for panel in (demand_ax, voltage_ax):
            panel.axvspan(8, 19, color="#f6e8da", zorder=0)
            panel.axvline(h, lw=1, color=MUTED, alpha=.8)
            panel.set(xlim=(0, 24), xticks=[0, 8, 16, 24])
            panel.grid(axis="y", alpha=.7)
        demand_ax.plot(hour, 100 * load, color=BLUE, lw=1.8)
        demand_ax.scatter(h, 100 * load[i], color=BLUE, s=28, zorder=4)
        demand_ax.set_title("Demand (% of base)", loc="left", fontsize=10)
        demand_ax.set_ylim(82, 125)
        voltage_ax.plot(hour, min_intact, color=MUTED, ls="--", lw=1.35, label="Intact")
        voltage_ax.plot(hour, min_vm, color=BLUE, lw=1.8, label="Shown")
        voltage_ax.scatter(h, min_vm[i], color=BLUE, s=28, zorder=4)
        voltage_ax.set_title("Minimum bus voltage (p.u.)", loc="left", fontsize=10)
        voltage_ax.set_ylim(min(min_vm) - .005, max(min_intact) + .008)
        voltage_ax.set_xlabel("Hour")
        voltage_ax.legend(loc="lower left", frameon=False, fontsize=7)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(pixels[:, :, :3].copy()).quantize(colors=96))
        if np.isclose(h, 17):
            fig.savefig(OUT / "branch_outage.png", dpi=115)
    frames[0].save(OUT / "branch_outage.gif", save_all=True, append_images=frames[1:],
                   duration=170, loop=0, optimize=True)
    plt.close(fig)
    path = ROOT / "results" / "demo_ieee14.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["hour", "load_multiple", "branch_2_4_open", "min_vm_shown_pu",
                         "min_vm_intact_pu", "max_paired_delta_vm_pu",
                         "intact_mismatch_pu", "open_mismatch_pu"])
        writer.writerows(frame_data)
    print(f"{len(hour)*2} paired demo solves; worst AC residual "
          f"{max(intact.max_mismatch_pu.max(), trip.max_mismatch_pu.max()):.2e} p.u.")
    print(f"Voltage-change range during branch opening: {min(paired_change[peak]):.5f}–"
          f"{max(paired_change[peak]):.5f} p.u.")


def throughput_figure():
    rows = read_csv("scaling/timings.csv")
    names = {
        "texas2000": "ACTIVSg2000", "texas_n1": "ACTIVSg2000 / open branch",
        "pegase9241": "PEGASE 9,241", "activsg10k": "ACTIVSg10k",
        "pegase13659": "PEGASE 13,659", "activsg25k": "ACTIVSg25k",
    }
    fig = plt.figure(figsize=(9.6, 4.7))
    caption(fig, "How batch size changes TPU throughput",
            "One TPU v5e · refined AC solver · warm timings include host-side residuals")
    ax = fig.add_axes([.09, .17, .55, .61])
    for (key, label), color, marker in zip(names.items(), COLORS, "os^DPh"):
        data = sorted((r for r in rows if r["grid"] == key and r["mode"] == "refined"),
                      key=lambda r: int(r["batch"]))
        ax.plot([int(r["batch"]) for r in data], [float(r["valid_per_s"]) for r in data],
                color=color, marker=marker, label=label, lw=1.7, ms=5.5)
    ax.set(xscale="log", yscale="log", xlabel="Operating points per batch",
           ylabel="Validated solves per second", xticks=[1, 16, 64, 128, 256, 1024],
           xticklabels=["1", "16", "64", "128", "256", "1,024"])
    ax.grid(alpha=.8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, .67), frameon=False, fontsize=9)
    fig.text(.67, .75, "2,048-solve paired workload", fontsize=11, weight="bold")
    j = json.loads((ROOT / "results/paired_line/julia12.json").read_text())
    t = json.loads((ROOT / "results/paired_line/tpu.json").read_text())
    fig.text(.67, .69, f"TPU {t['median_pair_s']:.2f} s · Julia {j['median_pair_s']:.2f} s",
             fontsize=10, color=MUTED)
    fig.text(.67, .64, f"{j['median_pair_s']/t['median_pair_s']:.1f}× with 12 Julia CPU threads",
             fontsize=9, color=MUTED)
    fig.savefig(OUT / "throughput.png", dpi=145)
    plt.close(fig)


def validation_figure():
    sources = [
        (read_csv("tpu_v5e/scenarios.csv"), BLUE, "TPU v5e"),
        (read_csv("cpu_additional/scenarios.csv"), ORANGE, "JAX CPU"),
    ]
    fig = plt.figure(figsize=(9.6, 4.9))
    caption(fig, "Voltage agreement with Julia across nine cases",
            "Each point is one compared snapshot’s maximum bus-voltage difference.")
    ax = fig.add_axes([.18, .16, .75, .65])
    cases = sorted({(int(r["active_buses"]), r["grid"]) for data, _, _ in sources for r in data})
    labels = {"case24_ieee_rts": "IEEE RTS 24", "texas2000": "ACTIVSg2000", "case39": "New England 39"}
    for data, color, note in sources:
        x, y = [], []
        for idx, (size, key) in enumerate(cases):
            vals = sorted(max(1e-16, float(r["vm_max_pu"])) for r in data
                          if r["grid"] == key and r["mode"] == "refined" and r["status"] == "pass")
            x.extend(vals)
            y.extend(idx + np.linspace(-.21, .21, len(vals)))
        ax.scatter(x, y, color=color, s=19, alpha=.78, label=note)
    ax.axvline(1e-4, color=MUTED, lw=1, ls="--")
    ax.text(1e-4 / 1.25, 0, "Pass threshold", ha="right", va="center", color=MUTED, fontsize=9)
    ax.set(xscale="log", xlim=(7e-17, 2e-4), xlabel="Maximum |Δ voltage magnitude| (p.u.)",
           yticks=range(len(cases)), yticklabels=[labels.get(k, f"{n}-bus") for n, k in cases])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.9)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "validation.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    voltage_animation()
    throughput_figure()
    validation_figure()
