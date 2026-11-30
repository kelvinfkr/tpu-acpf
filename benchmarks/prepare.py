"""Write deterministic, solver-independent PowerModels network snapshots."""

import argparse
import copy
import gzip
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ("case14", "case30", "case118", "texas2000")
ADDITIONAL_CASES = ("case9", "case24_ieee_rts", "case39", "case57", "case300")
CASES = DEFAULT_CASES + ADDITIONAL_CASES


def ieee_case(name):
    pc = getattr(importlib.import_module("pypower." + name), name)()
    base = float(pc["baseMVA"])
    d = {k: {} for k in ("bus", "gen", "branch", "load", "shunt")}
    d["baseMVA"] = base
    for b in np.asarray(pc["bus"], dtype=float):
        i = int(b[0])
        d["bus"][str(i)] = dict(
            index=i,
            bus_i=i,
            bus_type=int(b[1]),
            vm=b[7],
            va=np.deg2rad(b[8]),
            vmin=b[12],
            vmax=b[11],
            base_kv=b[9],
        )
        if b[2] or b[3]:
            d["load"][str(i)] = dict(
                index=i, load_bus=i, pd=b[2] / base, qd=b[3] / base, status=1
            )
        if b[4] or b[5]:
            d["shunt"][str(i)] = dict(
                index=i, shunt_bus=i, gs=b[4] / base, bs=b[5] / base, status=1
            )
    for i, g in enumerate(np.asarray(pc["gen"], dtype=float), 1):
        d["gen"][str(i)] = dict(
            index=i,
            gen_bus=int(g[0]),
            pg=g[1] / base,
            qg=g[2] / base,
            qmax=g[3] / base,
            qmin=g[4] / base,
            vg=g[5],
            gen_status=int(g[7]),
            pmax=g[8] / base,
            pmin=g[9] / base,
        )
        if g[7] and d["bus"][str(int(g[0]))]["bus_type"] in (2, 3):
            d["bus"][str(int(g[0]))]["vm"] = g[5]
    for i, b in enumerate(np.asarray(pc["branch"], dtype=float), 1):
        d["branch"][str(i)] = dict(
            index=i,
            f_bus=int(b[0]),
            t_bus=int(b[1]),
            br_r=b[2],
            br_x=b[3],
            b_fr=b[4] / 2,
            b_to=b[4] / 2,
            g_fr=0.0,
            g_to=0.0,
            tap=b[8] or 1.0,
            shift=np.deg2rad(b[9]),
            br_status=int(b[10]),
            rate_a=b[5] / base,
            angmin=np.deg2rad(b[11]),
            angmax=np.deg2rad(b[12]),
        )
    return d


def base_case(name):
    if name == "texas2000":
        with gzip.open(ROOT / "data/texas_grid_ac.json.gz", "rt") as f:
            d = json.load(f)
    else:
        d = ieee_case(name)
    inactive = {int(k) for k, b in d["bus"].items() if b["bus_type"] == 4}
    d["bus"] = {k: v for k, v in d["bus"].items() if int(k) not in inactive}
    for group, bus_field, status in [
        ("gen", "gen_bus", "gen_status"),
        ("load", "load_bus", "status"),
        ("shunt", "shunt_bus", "status"),
    ]:
        d[group] = {
            k: v
            for k, v in d[group].items()
            if v[bus_field] not in inactive and v[status]
        }
        for k, v in d[group].items():
            v.setdefault("index", int(k))
    d["branch"] = {
        k: v
        for k, v in d["branch"].items()
        if v["f_bus"] not in inactive and v["t_bus"] not in inactive and v["br_status"]
    }
    for k, b in d["branch"].items():
        b.setdefault("angmin", -np.pi)
        b.setdefault("angmax", np.pi)
    # PowerModels' native AC solver fixes the reference phase at zero. Preserve
    # every inter-bus angle difference, including IEEE 118's 30-degree offset.
    ref_angle = next(b["va"] for b in d["bus"].values() if b["bus_type"] == 3)
    for b in d["bus"].values():
        b["va"] -= ref_angle
    d.update(name=name, per_unit=True, dcline={}, storage={}, switch={})
    return d


def active_components(d):
    loc = {int(k): i for i, k in enumerate(sorted(d["bus"], key=int))}
    active = [v for v in d["branch"].values() if v["br_status"]]
    f = [loc[b["f_bus"]] for b in active]
    t = [loc[b["t_bus"]] for b in active]
    adj = coo_matrix((np.ones(len(f)), (f, t)), shape=(len(loc), len(loc)))
    return connected_components(adj, directed=False, return_labels=False)


def outages(d, count, seed):
    rng = np.random.default_rng(seed)
    choices = rng.permutation(sorted(d["branch"], key=int))
    disabled = 0
    for k in choices:
        b = d["branch"][k]
        b["br_status"] = 0
        if active_components(d) == 1:
            disabled += 1
            if disabled == count:
                return
        else:
            b["br_status"] = 1
    raise ValueError("No suitable connected contingency")


def dispatch_scenario(d, name, seed):
    loads = list(d["load"].values())
    gens = list(d["gen"].values())
    buses = d["bus"]
    ref = next(b["bus_i"] for b in buses.values() if b["bus_type"] == 3)
    pvgens = [g for g in gens if buses[str(g["gen_bus"])]["bus_type"] == 2]
    if name in ("light", "heavy", "stress", "reactive_load") or name.startswith(
        "sample_"
    ):
        base = {"light": 0.80, "heavy": 1.15, "stress": 1.35}.get(name, 1.0)
        rng = np.random.default_rng(seed)
        if name.startswith("sample_"):
            base = rng.uniform(0.90, 1.12)
        for load in loads:
            local = base * (
                rng.uniform(0.98, 1.02) if name.startswith("sample_") else 1.0
            )
            load["pd"] *= local
            load["qd"] *= local * (1.25 if name == "reactive_load" else 1.0)
        for g in gens:
            if g["gen_bus"] != ref:
                g["pg"] *= base
    elif name == "redispatch":
        a, b = sorted(pvgens, key=lambda g: (-g["pmax"], g["index"]))[:2]
        other = next(
            (
                g
                for g in sorted(pvgens, key=lambda g: -g["pmax"])
                if g["gen_bus"] != a["gen_bus"]
            ),
            b,
        )
        delta = 0.02 * min(a["pmax"], other["pmax"])
        a["pg"] -= delta
        other["pg"] += delta
    elif name == "pv_setpoint":
        b = buses[str(pvgens[0]["gen_bus"])]
        b["vm"] += 0.01
        for g in gens:
            if g["gen_bus"] == b["bus_i"]:
                g["vg"] = b["vm"]
    elif name == "pv_to_pq":
        # PowerModels' native PF expects online generators only on PV/slack buses.
        # Represent each clamped unit as a signed load on its original PQ bus.
        i = pvgens[0]["gen_bus"]
        buses[str(i)]["bus_type"] = 1
        for g in gens:
            if g["gen_bus"] == i:
                g["gen_status"] = 0
                k = max(map(int, d["load"]), default=0) + 1
                d["load"][str(k)] = dict(
                    index=k, load_bus=i, pd=-g["pg"], qd=-g["qmax"], status=1
                )
    elif name == "tap_phase":
        br = next(
            (b for b in d["branch"].values() if b["tap"] != 1.0),
            next(iter(d["branch"].values())),
        )
        br["tap"] *= 1.025
        br["shift"] += np.deg2rad(3.0)
    elif name == "shunt":
        load = max(loads, key=lambda v: v["pd"])
        i = max(map(int, d["shunt"]), default=0) + 1
        d["shunt"][str(i)] = dict(
            index=i, shunt_bus=load["load_bus"], gs=0.0, bs=0.08, status=1
        )
    elif name in ("n1", "n2"):
        outages(d, int(name[1]), seed)
    elif name == "island":
        bus_id = next(b["bus_i"] for b in buses.values() if b["bus_type"] == 1)
        for br in d["branch"].values():
            if bus_id in (br["f_bus"], br["t_bus"]):
                br["br_status"] = 0
    elif name not in ("base", "flat_start"):
        raise ValueError(name)
    for b in buses.values():
        flat = name == "flat_start"
        b["vm_start"] = 1.0 if flat and b["bus_type"] == 1 else b["vm"]
        b["va_start"] = 0.0 if flat and b["bus_type"] != 3 else b["va"]
    return d


def prepare(out, cases, samples, seed):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    names = [
        "base",
        "light",
        "heavy",
        "stress",
        "reactive_load",
        "redispatch",
        "pv_setpoint",
        "pv_to_pq",
        "tap_phase",
        "shunt",
        "n1",
        "n2",
        "flat_start",
        "island",
    ]
    for name in cases:
        directory = root / "inputs" / name
        directory.mkdir(parents=True, exist_ok=True)
        base = base_case(name)
        assert active_components(base) == 1
        for idx, scenario in enumerate(
            names + [f"sample_{i:02d}" for i in range(samples)]
        ):
            # A connected N-2 needs two independent cycles in the base network.
            if scenario == "n2" and len(base["branch"]) - len(base["bus"]) < 1:
                continue
            case_seed = seed + 1000 * CASES.index(name) + idx
            d = dispatch_scenario(copy.deepcopy(base), scenario, case_seed)
            data = (
                json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            ).encode()
            target = directory / (scenario + ".json")
            target.write_bytes(data)
            rows.append(
                dict(
                    grid=name,
                    scenario=scenario,
                    seed=case_seed,
                    input=str(target.relative_to(root)),
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
    (root / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"{len(rows)} shared input snapshots in {root}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", default="work")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(DEFAULT_CASES))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261130)
    a = p.parse_args()
    if a.samples < 0:
        p.error("--samples must be nonnegative")
    prepare(a.work, a.cases, a.samples, a.seed)
