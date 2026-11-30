"""Build the self-contained Colab notebook from the checked-in numerical sources."""

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def bundle():
    names = sorted([
        *ROOT.glob("src/tpu_acpf/*.py"), *ROOT.glob("benchmarks/*.py"),
        *ROOT.glob("julia/*.jl"), *ROOT.glob("julia/*.toml"),
        ROOT / "requirements.txt", ROOT / "data/texas_grid_ac.json.gz",
    ])
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for path in names:
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(stream.getvalue(), mtime=0)


def main():
    archive = bundle()
    checksum = hashlib.sha256(archive).hexdigest()
    encoded = textwrap.wrap(base64.b64encode(archive).decode(), 100)
    cells = []

    def cell(kind, source):
        body = textwrap.dedent(source).strip() + "\n"
        entry = dict(cell_type=kind, metadata={}, source=body.splitlines(keepends=True),
                     id=hashlib.sha256(body.encode()).hexdigest()[:12])
        if kind == "code":
            entry.update(execution_count=None, outputs=[])
        cells.append(entry)

    cell("markdown", """
    # TPU-ACPF
    Solve three operating points on one of nine built-in electrical cases. The optional experiments compare the same inputs with Julia PowerModels on two branch configurations or on a selected large network. This notebook includes its numerical sources and synthetic Texas input. It can be run from a downloaded copy.
    """)
    cell("code", """
    # @title Experiment settings
    STARTER_CASE = "case14"  # @param ["case9", "case14", "case24_ieee_rts", "case30", "case39", "case57", "case118", "case300", "texas2000"]
    RUN_PAIRED = False  # @param {type:"boolean"}
    FULL_PAIRED = True  # @param {type:"boolean"}
    PLATFORM = "tpu"  # @param ["tpu", "gpu", "cpu"]
    JULIA_THREADS = 12  # @param {type:"integer"}
    SUBGRID_BUSES = 0  # @param ["0", "30000", "32000", "36000"] {type:"raw"}
    SUBGRID_PROFILES = 8  # @param {type:"integer"}
    LARGE_GRID = ""  # @param ["", "pegase9241", "activsg10k", "pegase13659", "activsg25k"]
    """)
    unpack = '''
    # @title Load the bundled solver and verified inputs
    import base64, hashlib, io, json, os, shutil, subprocess, sys, tarfile, urllib.request
    from importlib.metadata import distributions
    from pathlib import Path

    BUNDLE_SHA = "CHECKSUM"
    packed = base64.b64decode(ARCHIVE)
    if hashlib.sha256(packed).hexdigest() != BUNDLE_SHA:
        raise ValueError("The notebook bundle failed verification.")
    ROOT = (Path("/content") if Path("/content").is_dir() else Path.cwd()) / ("tpu-acpf-" + BUNDLE_SHA[:12])
    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        archive.extractall(ROOT, filter="data")
    packages = ["-r", str(ROOT/"requirements.txt")]
    if PLATFORM == "gpu":
        installed = {d.metadata["Name"].lower().replace("_", "-") for d in distributions() if d.metadata["Name"]}
        if installed.isdisjoint({"jax-cuda12-plugin", "jax-cuda13-plugin"}):
            packages.append("jax[cuda12]>=0.7.2,<0.12")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT/"src"), str(ROOT), os.environ.get("PYTHONPATH","")]),
           "OPENBLAS_NUM_THREADS":"2", "OMP_NUM_THREADS":"2", "PYTHONUNBUFFERED":"1"}
    def run(args, extra_env=None):
        subprocess.run(list(map(str, args)), cwd=ROOT, env={**env, **(extra_env or {})}, check=True)
    def python(script, *args, extra_env=None):
        run([sys.executable, ROOT/"benchmarks"/script, *args], extra_env=extra_env)
    '''
    data = "(\n" + "\n".join("    " + repr(part) for part in encoded) + "\n)"
    cell("code", textwrap.dedent(unpack).replace("CHECKSUM", checksum).replace("ARCHIVE", data))
    cell("code", '''
    # @title Three loading levels on the selected grid
    import textwrap
    import numpy as np
    starter = """
    import sys
    import jax
    import numpy as np
    from benchmarks.prepare import base_case
    from tpu_acpf import PowerFlow

    case, platform = sys.argv[1:]
    device = jax.devices()[0]
    if device.platform != platform:
        raise RuntimeError(f"Selected {platform}; JAX initialized {device.platform}.")
    pf = PowerFlow(base_case(case))
    scale = np.array([0.95, 1.0, 1.05])[:, None]
    flow = pf.solve(p=scale*pf.base_p, q=scale*pf.base_q)
    assert flow.converged.all()
    print(case, "|", device, "| maximum AC mismatch (p.u.)", flow.max_mismatch_pu)
    print("Minimum voltage by operating point (p.u.)", np.abs(flow.voltage).min(axis=1))
    print("First branch P/Q at both ends (p.u.)", pf.branch_flows(flow.voltage[1])[0])
    """
    run([sys.executable, "-c", textwrap.dedent(starter), STARTER_CASE, PLATFORM])
    ''')
    cell("markdown", """
    ## Compare with Julia
    Enable the paired experiment above, select TPU or GPU in Colab, and match PLATFORM to that runtime. Full mode uses 1,024 matched profiles. The short run uses four. Both codes run on the same host and compute each pair’s maximum change in bus voltage magnitude. The 25,000-bus option needs sufficient device and host memory.
    """)
    cell("code", """
    # @title Prepare Julia 1.10.14 for the optional experiments
    if RUN_PAIRED or LARGE_GRID or SUBGRID_BUSES:
        if JULIA_THREADS < 1:
            raise ValueError("JULIA_THREADS must be positive.")
        julia = shutil.which("julia")
        if not julia or subprocess.check_output([julia, "--version"], text=True).strip() != "julia version 1.10.14":
            julia = str(ROOT/"julia-1.10.14/bin/julia")
            if not Path(julia).exists():
                artifact = ROOT/"julia-runtime.tgz"
                urllib.request.urlretrieve("https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-1.10.14-linux-x86_64.tar.gz", artifact)
                with artifact.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if digest != "6fd79bad660a4e34205da931bdd3afc6d86613a8189b76acecb26e6f06a67386":
                    raise ValueError("Julia runtime checksum mismatch.")
                with tarfile.open(artifact) as archive:
                    archive.extractall(ROOT, filter="data")
        def julia_run(threads, *args):
            run([julia, f"-t{threads}", "--project="+str(ROOT/"julia"), *args],
                {"OPENBLAS_NUM_THREADS":"1", "JULIA_NUM_PRECOMPILE_TASKS":"4"})
        julia_run(4, "-e", "using Pkg; Pkg.instantiate()")
    """)
    cell("code", """
    # @title Matched branch-status comparison
    if RUN_PAIRED:
        work, out = ROOT/"work/paired", ROOT/"runs/paired"
        python("scale_inputs.py", "--work", work, "--grids", "texas2000")
        profile_file = work/"texas2000/profiles.json"
        if not FULL_PAIRED:
            short_profiles = json.loads(profile_file.read_text())[:4]
            profile_file.write_text(json.dumps(short_profiles, separators=(",",":"))+"\\n")
        python("branch_status.py", "--work", work, "--prepare")
        julia_run(4, ROOT/"julia/scale_reference.jl", work/"texas2000", work/"texas_branch1893_open")
        python("branch_status.py", "--work", work, "--out", out, "--require-backend", PLATFORM)
        julia_run(min(JULIA_THREADS, os.cpu_count() or 1), ROOT/"julia/paired_timing.jl", work, out/"julia.json")
        accelerator, cpu = [json.loads((out/name).read_text()) for name in ("gpu.json" if PLATFORM == "gpu" else "tpu.json", "julia.json")]
        n = accelerator["operating_states"]
        assert cpu["profiles_sha256"] == accelerator["input_sha256"][0]["profiles.json"]
        assert cpu["network_sha256"] == [h["network.json"] for h in accelerator["input_sha256"]]
        assert cpu["valid_pairs"] == n and accelerator["valid"] == [n, n]
        np.testing.assert_allclose(cpu["delta_vm_quantiles_pu"], accelerator["max_abs_delta_vm_quantiles_pu"], atol=1e-7, rtol=0)
        print("AC solves", 2*n, "| Julia threads", cpu["threads"])
        print("Warm seconds", PLATFORM, accelerator["median_pair_s"], "Julia", cpu["median_pair_s"])
        print("Warm speed ratio", cpu["median_pair_s"]/accelerator["median_pair_s"])
        print("Largest difference in paired voltage change (p.u.)", accelerator["delta_comparison_max_error_pu"])
        print("Per-pair output", out/"paired_states.csv")
    """)
    cell("code", """
    # @title Optional large-grid comparison
    if LARGE_GRID:
        work, out = ROOT/"work/scale", ROOT/"runs/scale"
        python("scale_inputs.py", "--work", work, "--grids", LARGE_GRID)
        julia_run(4, ROOT/"julia/scale_reference.jl", work/LARGE_GRID)
        python("scale_benchmark.py", "--work", work, "--out", out, "--grid", LARGE_GRID,
               "--modes", "refined", "--require-backend", PLATFORM)
        report = json.loads((out/(LARGE_GRID+".json")).read_text())
        for row in report["rows"]:
            print(row["batch"], "profiles |", row["valid"], "passed |", row["median_s"], "seconds")
    """)
    cell("code", """
    # @title Optional connected subgrid of ACTIVSg70k
    if SUBGRID_BUSES:
        work, source, out = ROOT/"work/subgrids", ROOT/"work/activsg70k", ROOT/"runs/subgrids"
        source.mkdir(parents=True, exist_ok=True)
        target = source/"case_ACTIVSg70k.m"
        if not target.exists():
            urllib.request.urlretrieve("https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/" + target.name, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != "5df8c785c75f174555d307e05ae279c51f888ebbd85c469dab3265baf3e96293":
                raise ValueError("Unexpected MATPOWER source SHA-256")
        julia_run(1, "-e", 'include(ARGS[1]); loadcase(ARGS[2])', ROOT/"julia/scale_reference.jl", source)
        python("subgrid_inputs.py", "--source", source, "--work", work, "--sizes", SUBGRID_BUSES,
               "--batches", *sorted({1, SUBGRID_PROFILES, 32}))
        grid = f"activsg70k_subgrid_{SUBGRID_BUSES}"
        julia_run(1, ROOT/"julia/scale_reference.jl", work/grid)
        memory = {}
        if PLATFORM == "gpu":
            memory = {
                "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "XLA_FLAGS": env.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0",
            }
        python("scale_benchmark.py", "--work", work, "--out", out, "--grid", grid,
               "--batches", SUBGRID_PROFILES, "--modes", "refined",
               "--require-backend", PLATFORM, extra_env=memory)
    """)
    doc = dict(nbformat=4, nbformat_minor=5, cells=cells,
               metadata={"colab":{"name":"TPU_ACPF.ipynb"}, "kernelspec":{
                    "name":"python3","display_name":"Python 3","language":"python"},
                    "language_info":{"name":"python"}})
    (ROOT/"notebooks/TPU_ACPF.ipynb").write_text(json.dumps(doc, ensure_ascii=False, indent=1)+"\n")


if __name__ == "__main__":
    main()
