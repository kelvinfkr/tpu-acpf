"""Extract connected ACTIVSg70k subgrids at a shared operating point."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from tpu_acpf.electrical import Network

SOURCE_SHA = "5df8c785c75f174555d307e05ae279c51f888ebbd85c469dab3265baf3e96293"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def connected_order(net):
    neighbors = [[] for _ in net.bus]
    for f, t in zip(net.f, net.t, strict=True):
        neighbors[f].append(t)
        neighbors[t].append(f)
    marked = {net.slack}
    queue = deque([net.slack])
    order = []
    while queue:
        at = queue.popleft()
        order.append(at)
        for other in sorted(neighbors[at]):
            if other not in marked:
                marked.add(other)
                queue.append(other)
    return order


def subgrid(data, net, nodes, voltage):
    keep = set(net.bus[nodes].tolist())
    retained = np.zeros(len(net.bus), dtype=bool)
    retained[nodes] = True
    branch_status = retained[net.f] & retained[net.t]
    branches = set(net.branch[branch_status].tolist())
    # Build only the standard fixed-topology AC fields consumed by both solvers.
    out = {k: data[k] for k in ("baseMVA", "per_unit")}
    out.update(name=f"ACTIVSg70k_subgrid_{len(nodes)}", dcline={}, storage={}, switch={})
    out["bus"] = {k: v for k, v in data["bus"].items() if int(k) in keep}
    out["branch"] = {k: v for k, v in data["branch"].items() if int(k) in branches}
    for table, field in (("gen", "gen_bus"), ("load", "load_bus"), ("shunt", "shunt_bus")):
        out[table] = {k: v for k, v in data[table].items() if v[field] in keep}

    # Preserve the complex power exported by each removed line at its retained terminal.
    f_cut = retained[net.f] & ~retained[net.t]
    t_cut = retained[net.t] & ~retained[net.f]
    flows, _, _ = net.outputs(voltage)
    terminal = np.zeros(len(net.bus), dtype=np.complex128)
    np.add.at(terminal, net.f[f_cut], flows[f_cut, 0] + 1j * flows[f_cut, 1])
    np.add.at(terminal, net.t[t_cut], flows[t_cut, 2] + 1j * flows[t_cut, 3])
    next_id = max(map(int, data["load"]), default=0) + 1
    for j in np.flatnonzero(terminal):
        s = terminal[j]
        out["load"][str(next_id)] = dict(
            index=next_id, load_bus=int(net.bus[j]), pd=s.real.item(),
            qd=s.imag.item(), status=1,
        )
        next_id += 1
    return out, int(f_cut.sum() + t_cut.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Folder with MATPOWER 8.1 ACTIVSg70k and normalized network.json")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[30000, 32000])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--seed", type=int, default=7226)
    parser.add_argument("--p-span", type=float, default=.04)
    parser.add_argument("--q-span", type=float, default=.05)
    args = parser.parse_args()
    if min(args.batches) < 1 or min(args.sizes) < 2:
        parser.error("batches must be positive and each subgrid must have at least two buses")
    if digest(args.source / "case_ACTIVSg70k.m") != SOURCE_SHA:
        raise ValueError("Unexpected MATPOWER source SHA-256")
    data = json.loads((args.source / "network.json").read_text())
    net = Network.read(data)
    order = connected_order(net)
    if len(order) != len(net.bus) or max(args.sizes) > len(order):
        raise ValueError("The normalized source must be connected and include the requested buses.")
    voltage = net.vm * np.exp(1j * net.va)
    count = max(args.batches)
    rng = np.random.default_rng(args.seed)
    profiles = np.column_stack((rng.uniform(1-args.p_span, 1+args.p_span, count),
                                rng.uniform(1-args.q_span, 1+args.q_span, count)))
    profiles[0] = [1., 1.]
    for count in args.sizes:
        case, boundary = subgrid(data, net, order[:count], voltage)
        folder = args.work / f"activsg70k_subgrid_{count}"
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "network.json", case)
        write_json(folder / "profiles.json", profiles.tolist())
        write_json(folder / "batches.json", args.batches)
        write_json(folder / "provenance.json", dict(
            source="MATPOWER 8.1 case_ACTIVSg70k.m", source_sha256=SOURCE_SHA,
            selection="Breadth-first from reference bus, with ascending bus IDs within each neighbor list",
            source_buses=len(net.bus), retained_buses=count,
            retained_branches=len(case["branch"]), cut_branches=boundary,
            active_injection_half_span=args.p_span, reactive_injection_half_span=args.q_span,
            seed=args.seed,
        ))
        print(folder.name, len(case["branch"]), "branches", boundary, "cut branches", flush=True)


if __name__ == "__main__":
    main()
