"""Run full flexref dynamics on two GPUs for a registered development try.

AI-written development harness. Use only inside the registered allocation.
Keep the entire schedule and original seeds. Limit the number of starts to
fit the 30-minute development allocation. This produces no gate verdict.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

GA = Path(os.path.abspath(__file__)).parents[4]
sys.path[:0] = [str(GA / "hooks"), str(GA / "analysis")]
import guard
from flexref_revision import source_tree
from model_identity import read_model
from parity_attempt import check_device, panel

PREP = GA / "runs/stage0_baseline/eval/scripts/prep_arm.py"
N = 64
STEPS = {"hightemp": 2000, "cool1": 2000, "cool2": 4000, "cool3": 4000}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_allocation(root, jid):
    require(not guard.blockers(), "campaign paused or approval pending")
    number = int(sys.argv[2])
    require(root.parent == GA / "runs/flexref_v2" and root.resolve() == root
            and number in (3, 4, 5) and root.name.startswith(f"try_{number:03d}_"),
            "wrong development directory")
    data = json.loads((GA / "state/ledger.json").read_bytes())
    job = data["jobs"][jid]
    require(jid.isdecimal() and (root / "jobid").read_text().strip() == jid
            and data["stages"]["flexref_v2"]["status"] == "active"
            and job["stage"] == "flexref_v2" and job["kind"] == "try"
            and job["n"] == number and job["run_dir"] == str(root)
            and not any(job.get(k) for k in ("result", "acct_state", "refunded", "parity_worker"))
            and job["source_tree"] == os.environ["H3GPU_SOURCE_TREE"] == source_tree(),
            "wrong, changed or finalized development allocation")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == sys.argv[1],
            "development harness changed after submission")


def check_outputs(work, starts):
    run = work / "run"
    log = (run / "log").read_text()
    for marker in (f"[gpu] flexref: {N} models,", "initial EM done:",
                   "final EM done:", "GPU flexref has finished"):
        require(log.count(marker) == 1, f"missing or ambiguous log marker: {marker}")
    for stage, steps in STEPS.items():
        pattern = rf"\[flexref\] {stage}: last cycle bath .*?; {stage} {steps} steps "
        require(len(re.findall(pattern, log)) == 1, f"incomplete {stage}")
    step, = run.glob("*_flexref")
    upstream, = run.glob("*_rigidbody")
    models = json.loads((step / "io.json").read_bytes())["output"]
    files = [*step.glob("*.pdb"), *step.glob("*.pdb.gz")]
    names = [m["file_name"].removesuffix(".gz") for m in models]
    origins = [m["ori_name"] for m in models]
    require(len(set(names)) == len(models) == len(files) == N
            and sorted(origins) == sorted(starts)
            and sorted(names) == sorted(f.name.removesuffix(".gz") for f in files),
            "missing, duplicate or unexpected model")
    by_name = dict(zip(names, models))
    for file in files:
        model = by_name[file.name.removesuffix(".gz")]
        origin = model["ori_name"]
        require(model["seed"] == starts[origin], "changed seed")
        base = upstream / origin.removesuffix(".gz")
        template, = [p for p in (base, Path(str(base) + ".gz")) if p.is_file()]
        record, ca = read_model(file, expected=origin, template=template)
        require({"score", "air"} <= record.keys() and len(ca["A"]) >= 3 and ca["B"],
                "incomplete model")
    return len(files)


def run_pair(root, pair, gpu):
    work = root / pair
    work.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(work / "triton_cache"), CUDA_CACHE_PATH=str(work / "cuda_cache"))
    for key in ("H3GPU_TRITON", "H3GPU_NO_TRITON", "H3GPU_NB_CFG", "H3GPU_TAD"):
        env.pop(key, None)
    diagnostic = sys.argv[2] == "3"
    if diagnostic:
        probe = Path(__file__).with_name("neighbor_probe.py")
        payload = probe.read_bytes()
        require(not probe.is_symlink() and hashlib.sha256(payload).hexdigest() == sys.argv[3],
                "wrong neighbor probe")
        with (work / "neighbor_probe.py").open("xb") as stream:
            stream.write(payload)
    device = subprocess.check_output([
        "nvidia-smi", "-i", gpu, "--query-gpu=uuid,name,driver_version",
        "--format=csv,noheader"], text=True).strip()
    check_device(device)
    (work / "device.txt").write_text(device + "\n")
    with (work / "prep.log").open("x") as stream:
        subprocess.run([sys.executable, str(PREP), "--pair", pair, "--arm", "flexref_short",
                        "--nmodels", str(N), "--offset", "0", "--out", str(work / "run"),
                        "--ncores", "4"], cwd=work, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    with (work / "seeds_in.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    starts = {row["model"]: int(row["seed"]) for row in rows}
    require(len(starts) == len(rows) == N and all(Path(k).name == k for k in starts),
            "invalid start inventory")
    cfg = work / "arm.cfg"
    text = cfg.read_text()
    require(text.endswith("debug = true\n") and "[flexref]" in text.splitlines(),
            "unexpected prepared configuration")
    cfg.write_text(text.removesuffix("debug = true\n") + "gpu = true\n")
    require(not guard.blockers(), "campaign paused before dynamics")
    entry = """
import os
from pathlib import Path
import haddock
if Path(haddock.__file__).resolve().parents[1] != Path(os.environ["H3GPU_RUN_DIR"]) / "src_snapshot":
    raise RuntimeError("wrong HADDOCK source")
from haddock.clis.cli import maincli
"""
    if diagnostic:
        entry += "import neighbor_probe\nneighbor_probe.install()\n"
    entry += "maincli()\n"
    print(f"{pair} starting on GPU {gpu}", flush=True)
    begin = time.monotonic()
    with (work / "haddock.out").open("x") as stream:
        process = subprocess.run([sys.executable, "-c", entry, "arm.cfg", "--extend-run", "run"],
                                 env=env, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
    elapsed = round(time.monotonic() - begin, 2)
    (work / "exit_code").write_text(f"{process.returncode}\n")
    process.check_returncode()
    count = check_outputs(work, starts)
    if diagnostic:
        for stage, n in STEPS.items():
            result = json.loads((work / f"neighbors_{stage}.json").read_bytes())
            require(result["stage"] == stage and result["steps"] == n
                    and len(result["events"]) >= 3, "incomplete neighbor probe")
    print(f"{pair} verified {count} models in {elapsed}s", flush=True)
    return dict(device=gpu, models=count, cli_seconds=elapsed, steps=STEPS)


def main():
    require(len(sys.argv) in (3, 4) and (sys.argv[2] == "3") == (len(sys.argv) == 4),
            "expected script hash, try number and (try 3 only) probe hash")
    root = Path(os.environ["H3GPU_RUN_DIR"])
    jid = os.environ["SLURM_JOB_ID"]
    check_allocation(root, jid)
    pairs = panel()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    require(len(devices) == len(set(devices)) == len(pairs) == 2 and all(devices)
            and (root / "devices").read_text().strip().split(",") == devices,
            "expected two distinct allocated GPUs")
    require(os.environ["PYTHONPATH"] == str(root / "src_snapshot"), "wrong source path")
    require(not any(os.path.lexists(root / name) for name in [*pairs, "dynamics.json"]),
            "stale development outputs")
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pair: pool.submit(run_pair, root, pair, gpu) for pair, gpu in zip(pairs, devices)}
        for pair, future in tasks.items():
            try:
                results[pair] = future.result()
            except Exception:
                print(f"{pair} failed", file=sys.stderr)
                traceback.print_exc()
    require(set(results) == set(pairs), "incomplete development run")
    check_allocation(root, jid)
    with (root / "dynamics.json").open("x") as stream:
        json.dump(dict(job=jid, source_tree=source_tree(), worker=sys.argv[1], pairs=results,
                       probe=sys.argv[3] if len(sys.argv) == 4 else None),
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
