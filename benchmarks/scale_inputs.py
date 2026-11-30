"""Prepare deterministic MATPOWER-scale load sweeps, with pinned source checksums."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from prepare import base_case, dispatch_scenario

SOURCES = {
    "activsg25k": (
        "case_ACTIVSg25k",
        "0b7c131ff6434491f5c0f76dedf67bff155d9cbb91ce67aef5ce275fd8bf3004",
    ),
    "pegase9241": (
        "case9241pegase",
        "593a58ecddb5af509ff94410a6630f81021b48fa31da0694ff516acfa9ea5f3b",
    ),
    "activsg10k": (
        "case_ACTIVSg10k",
        "ead10b25fecc4dcc02f88bacdfb3526fe8b8985b81f7e539c95abddb32575590",
    ),
    "pegase13659": (
        "case13659pegase",
        "6b4f7fec7a509db8291b0e3b2acefa0b164fdfc595085af9eda9634be65271dd",
    ),
}
BATCHES = {
    "activsg25k": [1, 16, 64],
    "texas2000": [1, 16, 64, 256, 1024],
    "texas_n1": [1, 64],
    "pegase9241": [1, 16, 64, 128],
    "activsg10k": [1, 16, 64, 128],
    "pegase13659": [1, 16, 64, 128],
}


def prepare_scale(work, grids, local_sources=None):
    for key in grids:
        folder = work / key
        folder.mkdir(parents=True, exist_ok=True)
        if key.startswith("texas"):
            d = dispatch_scenario(
                base_case("texas2000"), "n1" if key == "texas_n1" else "base", 20264140
            )
            (folder / "network.json").write_text(
                json.dumps(d, separators=(",", ":"), sort_keys=True) + "\n"
            )
        else:
            name, sha = SOURCES[key]
            target = folder / (name + ".m")
            if not target.exists():
                if local_sources:
                    content = (local_sources / target.name).read_bytes()
                else:
                    url = f"https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/{target.name}"
                    with urllib.request.urlopen(url, timeout=90) as response:
                        content = response.read()
                if hashlib.sha256(content).hexdigest() != sha:
                    raise ValueError(name + " source hash mismatch")
                target.write_bytes(content)
            if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                raise ValueError(name + " input changed")
        rng = np.random.default_rng(7226)
        size = max(BATCHES[key])
        # A fixed first profile and distinct active/reactive injection scales thereafter.
        scales = np.column_stack(
            (rng.uniform(0.96, 1.04, size), rng.uniform(0.95, 1.05, size))
        )
        scales[0] = [1.0, 1.0]
        (folder / "profiles.json").write_text(
            json.dumps(scales.tolist(), separators=(",", ":")) + "\n"
        )
        (folder / "batches.json").write_text(json.dumps(BATCHES[key]) + "\n")
        print(key, len(scales), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("scale_work"))
    p.add_argument("--grids", nargs="+", choices=list(BATCHES), default=list(BATCHES))
    p.add_argument("--local-sources", type=Path)
    a = p.parse_args()
    prepare_scale(a.work, a.grids, a.local_sources)
