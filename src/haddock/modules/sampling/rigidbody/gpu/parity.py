"""Gate-1 parity harness for the GPU rigid-body scoring terms.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

Why CNS is re-run instead of reading the original models: ``rigidbody.cns``
computes its energy REMARKs and then, with ``reorient=true`` (the default),
rotates the complex (``coor orient``) before writing it. CNS's surface (BSA,
desolvation, hence the score) is computed on slicing planes fixed in the lab
frame, so it is not rotation invariant, and the REMARKs of a written model
cannot be reproduced from its coordinates (up to ~7 A^2 of BSA). Here CNS runs
the unmodified rigidbody protocol (same HADDOCK input generator, same seed
``iniseed + model``) with ONE added statement that writes the coordinates just
before ``coor orient``; the REMARKs and those coordinates then describe the
same frame, i.e. "GPU vs CNS energies for the same input coordinates".

    python -m haddock.modules.sampling.rigidbody.gpu.parity ref  --pair P --work D --models 5001:10000:41 --n 120 --jobs 8
    python -m haddock.modules.sampling.rigidbody.gpu.parity gpu  --pair P --work D --out parity_P.csv [--device cuda]

Output CSV columns: pair,model,term,cns,gpu  (terms vdw elec air desolv bsa score).
"""
import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[4]                     # .../src
REPO = SRC.parent
# the campaign folder; set H3GPU_GA when running from a copy of src/
GA = Path(os.environ.get("H3GPU_GA", str(REPO / "gpu_agent")))
CNS_DIR = HERE.parent / "cns"
# CNS is run from the unmodified reference install that made the original
# runs, with the same minimal environment HADDOCK's CNSJob gives it (only
# MODULE, MODDIR, TOPPAR). Both matter for bit-reproducing the original models:
# the rigid-body minimisation is chaotic, and even this checkout's toppar
# (whose carbohydrate.param has a few extra bond/angle entries irrelevant to a
# protein) changes the trajectory of the same seed.
REF_HADDOCK = Path("/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/"
                   "site-packages/haddock")
REF_MODULE = REF_HADDOCK / "modules" / "sampling" / "rigidbody" / "cns"
TOPPAR = REF_HADDOCK / "cns" / "toppar"
CNS_EXE = REF_HADDOCK / "cns" / "bin" / "x86_64-linux.bin"
TERMS = ("vdw", "elec", "air", "desolv", "bsa", "score")
PRE = "_preorient"


def pair_row(pair):
    held = set((GA / "panels" / "validation_pairs.txt").read_text().split())
    if pair in held:
        sys.exit(f"refusing held-out validation pair {pair}")
    with open(GA / "panels" / "pair_index.csv") as fh:
        for row in csv.DictReader(fh):
            if row["pair"] == pair:
                return row
    sys.exit(f"pair {pair} not in pair_index.csv")


def gunzip_to(src, dst):
    src = Path(src)
    if src.suffix == ".gz":
        with gzip.open(src, "rb") as i, open(dst, "wb") as o:
            shutil.copyfileobj(i, o)
    else:
        shutil.copy(src, dst)


def setup(pair, work):
    """Copy the original run's rigidbody inputs into work/inputs (read-only use
    of the reference directory). Returns (params, names)."""
    from haddock.gear.config import load as load_cfg

    run = Path(pair_row(pair)["haddock_run"])
    inp = work / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(run / "01_rigidbody" / "params.cfg")["final_cfg"]
    params = dict(cfg[[k for k in cfg if k.startswith("rigidbody")][0]])
    names = {}
    for f in sorted((run / "00_topoaa").iterdir()):
        if f.name.endswith((".pdb.gz", ".psf.gz", ".pdb", ".psf")):
            dst = inp / f.name.replace(".gz", "")
            if not dst.exists():
                gunzip_to(f, dst)
    tbl = Path(params["ambig_fname"]).name
    if not (inp / tbl).exists():
        shutil.copy(run / params["ambig_fname"], inp / tbl)
    names["tbl"] = tbl
    names["psf"] = sorted(p.name for p in inp.glob("*.psf"))
    names["pdb"] = sorted(p.name for p in inp.glob("*.pdb") if not p.name.startswith("rigidbody"))
    # receptor first, then peptide (the order of the original io.json)
    io = (run / "00_topoaa" / "io.json").read_text()
    names["psf"].sort(key=lambda n: io.find(n.replace(".psf", "")))
    names["pdb"].sort(key=lambda n: io.find(n.replace(".pdb", "")))
    return params, names


def make_input(params, names, model, outname):
    from haddock.libs.libcns import load_workflow_params, prepare_multiple_input, write_eval_line

    s = load_workflow_params(**params)
    s += write_eval_line("ambig_fname", names["tbl"])
    s += prepare_multiple_input(names["pdb"], names["psf"])
    s += "\n! Output structure\n" + write_eval_line("output_pdb_filename", outname)
    s += write_eval_line("count", model)
    s += write_eval_line("prot_segid_1", "A") + write_eval_line("prot_segid_2", "B")
    s += write_eval_line("seed", int(params["iniseed"]) + model)
    recipe = (REF_MODULE / "rigidbody.cns").read_text()
    key = "if ($reorient eq true) then"
    i = recipe.rindex(key)
    pre = outname.replace(".pdb", PRE + ".pdb")
    recipe = (recipe[:i] + f"write coordinates format=pdbo output={pre} end\n" + recipe[i:])
    return s + recipe


def run_cns(work, model):
    d = work / "inputs"
    name = f"rigidbody_{model}.pdb"
    env = dict(MODULE=str(REF_MODULE), MODDIR=".", TOPPAR=str(TOPPAR))
    with open(d / f"rigidbody_{model}.inp") as fi, open(d / f"rigidbody_{model}.out", "w") as fo:
        rc = subprocess.call([str(CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT,
                             cwd=d, env=env)
    pre = d / name.replace(".pdb", PRE + ".pdb")
    ok = rc == 0 and pre.exists()
    if ok:
        (d / f"rigidbody_{model}.out").unlink()
        (d / f"rigidbody_{model}.inp").unlink()
    return model, ok


def cmd_ref(a):
    work = Path(a.work)
    params, names = setup(a.pair, work)
    lo, hi, st = (int(v) for v in a.models.split(":"))
    models = list(range(lo, hi + 1, st))[: a.n]
    todo = [m for m in models
            if not (work / "inputs" / f"rigidbody_{m}{PRE}.pdb").exists()]
    t0 = time.time()
    cwd = os.getcwd()
    os.chdir(work / "inputs")          # prepare_multiple_input reads the PDBs
    try:
        for m in todo:
            Path(f"rigidbody_{m}.inp").write_text(make_input(params, names, m, f"rigidbody_{m}.pdb"))
    finally:
        os.chdir(cwd)
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda m: run_cns(work, m), todo))
    bad = [m for m, ok in res if not ok]
    (work / "models.txt").write_text("\n".join(str(m) for m in models) + "\n")
    print(f"ref {a.pair}: {len(todo)} CNS runs in {time.time() - t0:.0f}s, failed: {bad}")
    # do the re-runs reproduce the original models' REMARKs?
    run = Path(pair_row(a.pair)["haddock_run"]) / "01_rigidbody"
    same = diff = 0
    for m in models:
        f = work / "inputs" / f"rigidbody_{m}{PRE}.pdb"
        o = run / f"rigidbody_{m}.pdb.gz"
        if f.exists() and o.exists():
            with gzip.open(o, "rt") as fh:
                orig = {k: v for k, v in _remarks(fh).items()}
            with open(f) as fh:
                new = _remarks(fh)
            if orig == new:
                same += 1
            else:
                diff += 1
    print(f"ref {a.pair}: REMARKs identical to the original model: {same}, different: {diff}")
    return 1 if bad else 0


def read_remarks(path):
    with open(path) as fh:
        return _remarks(fh)


def _remarks(lines):
    out = {}
    for line in lines:
        if line.startswith("REMARK energies:"):
            f = [float(v) for v in line.split(":", 1)[1].split(",")]
            out["vdw"], out["elec"], out["air"] = f[5], f[6], f[7]
        elif line.startswith("REMARK Desolvation energy:"):
            out["desolv"] = float(line.split(":")[1])
        elif line.startswith("REMARK buried surface area:"):
            out["bsa"] = float(line.split(":")[1])
        elif line.startswith("REMARK HADDOCK score:"):
            out["score"] = float(line.split(":")[1])
    return out


def cmd_gpu(a):
    import torch

    from . import cnsio
    from . import solvation_ref as sr
    from .energy_gpu import RigidScorer
    from .protocol_ref import CNSRandom

    work = Path(a.work)
    params, names = setup(a.pair, work)
    d = work / "inputs"
    top = cnsio.read_mtf(d / names["psf"][0])
    for p in names["psf"][1:]:
        top.extend(cnsio.read_mtf(d / p))
    nb, fix = cnsio.read_oplsx(TOPPAR / "protein-allhdg5-4.param")
    ut, A, B = cnsio.lj_tables(top.type, nb, fix)
    ti = np.array([ut.index(t.upper()) for t in top.type])
    seg = np.array(top.segid)
    ia, ib = np.nonzero(seg == "A")[0], np.nonzero(seg == "B")[0]
    rest = cnsio.read_tbl(d / names["tbl"], top)
    rad = sr.surface_radii(ti, A, B)
    asp = sr.asp_cns(top)
    dt = torch.float64 if a.fp64 else torch.float32
    sc = RigidScorer(ia, ib, ti, top.charge, A, B, rest, rad, asp, device=a.device, dtype=dt)
    chains = [torch.as_tensor(ia, device=sc.dev), torch.as_tensor(ib, device=sc.dev)]
    npart = int(params.get("npart", 2))
    randrem = bool(params.get("randremoval", True)) and len(rest) >= npart
    w = {k: float(params[f"w_{k}"]) for k in ("vdw", "elec", "air", "bsa", "desolv")}
    scale = float(params.get("ambig_scale", 50.0))
    models = [int(v) for v in (work / "models.txt").read_text().split()]
    rows = []
    t0 = time.time()
    for m in models:
        f = d / f"rigidbody_{m}{PRE}.pdb"
        if not f.exists():
            continue
        cns = read_remarks(f)
        x = cnsio.read_pdb_coords(f, top)
        rnd = CNSRandom(int(params["iniseed"]) + m)
        act = (np.array([1 + int(npart * rnd()) for _ in rest]) != npart) if randrem \
            else np.ones(len(rest), bool)
        X = torch.as_tensor(x[None], device=sc.dev, dtype=dt)
        vdw, elec = sc.nonbonded(X)
        air = sc.air(X, torch.as_tensor(act[None], device=sc.dev), scale)
        bsa, desolv = sc.bsa_desolv(X[0], chains)
        g = dict(vdw=float(vdw[0]), elec=float(elec[0]), air=float(air[0]),
                 bsa=float(bsa), desolv=float(desolv))
        g["score"] = sum(w[k] * g[k] for k in w)
        for t in TERMS:
            rows.append((a.pair, m, t, cns.get(t, float("nan")), g[t]))
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    with open(a.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["pair", "model", "term", "cns", "gpu"])
        wr.writerows(rows)
    print(f"gpu {a.pair}: {len(rows) // len(TERMS)} models in {time.time() - t0:.1f}s -> {a.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "gpu"])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="5001:10000:41")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp64", action="store_true")
    a = ap.parse_args(argv)
    return {"ref": cmd_ref, "gpu": cmd_gpu}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
