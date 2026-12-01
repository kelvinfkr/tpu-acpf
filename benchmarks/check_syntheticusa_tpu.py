"""Check SyntheticUSA device identity, matched input hashes and timings."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("reference", type=Path, help="Julia summary or regenerated julia_timing.json")
    args = parser.parse_args()

    def report(name):
        return json.loads((args.reports / f"{name}.json").read_text())

    reference = json.loads(args.reference.read_text())
    hardware = report("hardware")
    runtime = report("runtime")
    if hardware["platform"] != "tpu" or hardware["device_count"] < 1:
        raise ValueError("The runtime did not report a TPU")
    expected = {f"syntheticusa_{backend}_{batch}"
                for backend in ("tpu-hybrid", "scipy") for batch in (1, 8)}
    if set(runtime) != expected:
        raise ValueError("The runtime report does not contain all four expected runs")
    for batch in (1, 8):
        for backend in ("tpu-hybrid", "scipy"):
            name = f"syntheticusa_{backend}_{batch}"
            data = report(name)
            if backend == "tpu-hybrid" and data["tpu_model"] != hardware["device"]:
                raise ValueError(f"{name} TPU model differs from the runtime probe")
            if data["sha256"] != reference["sha256"]:
                raise ValueError(f"{name} inputs or reference solutions differ from Julia")
            if (data["buses"], data["branches"], data["fixed_hvdc_links"]) != (82000, 104121, 9):
                raise ValueError(f"{name} network dimensions differ from SyntheticUSA")
            if (runtime[name]["exit_code"] != 0 or runtime[name]["valid"] != batch
                    or not batch == data["profiles"] == data["valid"] == data["julia_valid"]
                    or data["nonfinite"] or any(data["threshold_violations"].values())
                    or not all(reference["valid"][:batch])):
                raise ValueError(f"{name} has failed profiles")
            times = data["solve_s"]
            if len(times) < 3 or any(not isfinite(t) or t <= 0 for t in times):
                raise ValueError(f"{name} has incomplete or invalid timings")
            warm = median(times[1:])
            if (not isclose(warm, runtime[name]["warm_median_s"], rel_tol=1e-12)
                    or not isclose(times[0], runtime[name]["first_s"], rel_tol=1e-12)):
                raise ValueError(f"{name} timing disagrees with the runtime report")
            print(f"{name}: {batch}/{batch} validated, setup {data['setup_s']:.3f} s, "
                  f"first {times[0]:.3f} s, warm {warm:.3f} s")
    print(f"TPU device 0: {hardware['device']} ({hardware['device_count']} visible)")


if __name__ == "__main__":
    main()
