"""Pair exact input hashes and branch IDs, and compare TPU results to Julia PowerModels."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform

import jax
import jaxlib
import numpy as np
import scipy
from tpu_acpf.electrical import Network
from tpu_acpf.solver import factors, solve_group

LIMITS = {
    "vm_max_pu": 1e-4,
    "angle_max_deg": 0.01,
    "p_flow_max_mw": 0.25,
    "q_flow_max_mvar": 0.25,
    "slack_p_error_mw": 0.25,
    "slack_q_error_mvar": 0.25,
    "mismatch_max_pu": 1e-3,
}


def errors(n, v, ref):
    if not np.array_equal(n.bus, ref["bus_id"]) or not np.array_equal(
        n.branch, ref["branch_id"]
    ):
        raise ValueError("Bus or terminal ordering differs from Julia")
    vr = np.array(ref["vm"]) * np.exp(1j * np.array(ref["va"]))
    jf = np.array(ref["flow"])
    js = complex(*ref["slack_pq"])
    f, s, res = n.outputs(v)
    checkf, checks, checkr = n.outputs(vr)
    if (
        ref["slack_bus"] != n.bus[n.slack]
        or checkr > 1e-7
        or np.max(abs(checkf - jf)) > 1e-7
        or abs(checks - js) > 1e-7
    ):
        raise ValueError(
            f"Independent reference audit failed: mismatch={checkr:g}, flow={np.max(abs(checkf - jf)):g}, slack={abs(checks - js):g}"
        )
    # Both solvers fix the same slack angle, including nonzero angles.
    dm = abs(abs(v) - abs(vr))
    da = abs(np.rad2deg(np.angle(v * np.conj(vr))))
    delta_f = abs(f - jf) * n.base
    ratio = lambda x: np.maximum(np.hypot(x[:, 0], x[:, 1]), np.hypot(x[:, 2], x[:, 3]))
    rated = n.rate > 0
    crossings = int(
        np.count_nonzero(((ratio(f) > n.rate) != (ratio(jf) > n.rate)) & rated)
    )
    return dict(
        vm_max_pu=float(dm.max()),
        vm_rms_pu=float(np.sqrt(np.mean(dm**2))),
        angle_max_deg=float(da.max()),
        phasor_max_pu=float(abs(v - vr).max()),
        p_flow_max_mw=float(delta_f[:, [0, 2]].max()),
        q_flow_max_mvar=float(delta_f[:, [1, 3]].max()),
        slack_p_error_mw=float(abs((s - js).real) * n.base),
        slack_q_error_mvar=float(abs((s - js).imag) * n.base),
        mismatch_max_pu=res,
        julia_mismatch_pu=checkr,
        overload_disagreements=crossings,
        undervoltage_disagreements=int(
            np.count_nonzero((abs(v) < 0.90) != (abs(vr) < 0.90))
        ),
    )


def run(work, out, required, modes, save_arrays):
    if required and jax.default_backend() != required:
        raise RuntimeError(
            f"Requested {required}, JAX selected {jax.default_backend()}"
        )
    out.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    rows = []
    versions = set()
    for item in json.loads((work / "manifest.json").read_text()):
        raw = (work / item["input"]).read_bytes()
        ref = json.loads(
            (work / "julia" / item["grid"] / (item["scenario"] + ".json")).read_bytes()
        )
        if (
            hashlib.sha256(raw).hexdigest() != item["sha256"]
            or ref["sha256"] != item["sha256"]
        ):
            raise ValueError(f"Input changed: {item['input']}")
        n = Network.read(json.loads(raw))
        versions.add((ref["julia_version"], ref["powermodels_version"]))
        row = {
            **item,
            "julia_status": ref["status"],
            "active_buses": len(n.bus),
            "active_branches": len(n.branch),
        }
        if not n.connected or ref["status"] != "ok":
            for mode in modes:
                status = "disconnected" if not n.connected else "reference_unavailable"
                rows.append(
                    {
                        **row,
                        "mode": mode,
                        "status": status,
                        "status_agrees": status == ref["status"],
                    }
                )
            continue
        groups[(item["grid"], n.key())].append((row, n, ref))
    if len(versions) != 1:
        raise ValueError(f"Mixed reference versions: {versions}")
    for (grid, _), items in groups.items():
        print(
            f"{grid}: {len(items)} snapshot(s), {items[0][0]['scenario']}", flush=True
        )
        nets = [i[1] for i in items]
        fs = factors(nets[0])
        for mode in modes:
            volts = solve_group(nets, mode, fs)
            for (base, n, ref), volts_case in zip(items, volts, strict=True):
                finite = bool(np.all(np.isfinite(volts_case)))
                metrics = errors(n, volts_case, ref) if finite else {}
                good = finite and all(
                    metrics[k] <= limit for k, limit in LIMITS.items()
                )
                rows.append(
                    {
                        **base,
                        "mode": mode,
                        "status": "pass"
                        if good
                        else "out_of_tolerance"
                        if finite
                        else "nonfinite",
                        "status_agrees": finite
                        and metrics["mismatch_max_pu"] <= LIMITS["mismatch_max_pu"],
                        **metrics,
                    }
                )
                if save_arrays and finite:
                    target = out / "arrays" / grid / mode
                    target.mkdir(parents=True, exist_ok=True)
                    f, slack, _ = n.outputs(volts_case)
                    np.savez_compressed(
                        target / (base["scenario"] + ".npz"),
                        input_sha256=base["sha256"],
                        bus_id=n.bus,
                        branch_id=n.branch,
                        platform=jax.default_backend(),
                        candidate_vm=np.abs(volts_case),
                        candidate_va=np.angle(volts_case),
                        candidate_flow_pu=f,
                        candidate_slack_pq_pu=[slack.real, slack.imag],
                        julia_vm=ref["vm"],
                        julia_va=ref["va"],
                        julia_flow_pu=ref["flow"],
                        julia_slack_pq_pu=ref["slack_pq"],
                    )
        del fs
    rows.sort(key=lambda x: (x["grid"], x["scenario"], x["mode"]))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "scenarios.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    ver = next(iter(versions))
    summary = {
        "backend": jax.default_backend(),
        "devices": [str(d.device_kind) for d in jax.devices()],
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "julia": ver[0],
        "powermodels": ver[1],
        "limits": LIMITS,
        "counts": {},
        "worst": {},
    }
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        summary["counts"][mode] = {
            s: sum(r["status"] == s for r in subset)
            for s in sorted({r["status"] for r in subset})
        }
        scored = [r for r in subset if "vm_max_pu" in r]
        summary["worst"][mode] = {}
        for k in [
            *LIMITS,
            "phasor_max_pu",
            "overload_disagreements",
            "undervoltage_disagreements",
        ]:
            if scored:
                row = max(scored, key=lambda r: r[k])
                summary["worst"][mode][k] = {
                    "value": row[k],
                    "grid": row["grid"],
                    "scenario": row["scenario"],
                    "p95_scenario_max": float(
                        np.percentile([r[k] for r in scored], 95)
                    ),
                }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["counts"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-platform", choices=("tpu", "cpu", "gpu"))
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("original", "original_lu", "lu_high", "centered", "refined"),
        default=["original", "original_lu", "lu_high", "centered", "refined"],
    )
    p.add_argument("--save-arrays", action="store_true")
    a = p.parse_args()
    run(a.work, a.out, a.require_platform, a.modes, a.save_arrays)
