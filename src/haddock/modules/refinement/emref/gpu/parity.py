"""Gate-1 parity harness for the GPU emref energy terms.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN (AI-POLICY.md).

"GPU energies vs CNS energies for the same input coordinates" (STATS_PLAN §6):

* ref: CNS (the unmodified 2026.5.0 install, its toppar, the HADDOCK input
  generator, the model's own seed) runs ``emref.cns`` with ``nemsteps = 0`` on
  an emref INPUT model of a dev pair (the flexref model that 04_seletop passed
  to 05_emref). With nemsteps = 0 the three ``minimize powell`` calls change no
  coordinate, so CNS writes its REMARKs (energies, AIR, BSA, desolvation,
  HADDOCK score) for exactly the input coordinates. ``coor orient`` happens
  after the REMARKs, so they refer to the input frame.
* gpu: the same terms from engine.emref_terms (bonded, intermolecular vdw +
  cdie-shift elec, AIR at the emref main-noe parameters, BSA + desolvation from
  the rigidbody surface), on the coordinates of the input file.

    python -m haddock.modules.refinement.emref.gpu.parity ref --pair P --work D --n 120 --jobs 8
    python -m haddock.modules.refinement.emref.gpu.parity gpu --pair P --work D --out parity_P.csv

Output columns: pair,model,term,cns,gpu; terms bonds angles improper dihe vdw
elec air desolv bsa score. ``model`` is the emref output index (1..).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from haddock.modules.refinement.flexref.gpu import parity as fxp
from haddock.modules.sampling.rigidbody.gpu import parity as rbp

REF_HADDOCK = rbp.REF_HADDOCK
REF_MODULE = REF_HADDOCK / "modules" / "refinement" / "emref" / "cns"
TOPPAR = rbp.TOPPAR
CNS_EXE = rbp.CNS_EXE
TERMS = fxp.TERMS
read_remarks = fxp.read_remarks


def setup(pair, work):
    """Copy the original run's emref inputs into work/inputs (read-only use of
    the reference). Returns (params, names, inputs) where inputs maps the emref
    output index -> (flexref model file name, seed)."""
    from haddock.gear.config import load as load_cfg

    run = Path(rbp.pair_row(pair)["haddock_run"])
    inp = Path(work) / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(run / "05_emref" / "params.cfg")["final_cfg"]
    params = dict(cfg[[k for k in cfg if k.startswith("emref")][0]])
    for f in sorted((run / "00_topoaa").iterdir()):
        if f.name.endswith((".psf.gz", ".psf")):
            dst = inp / f.name.replace(".gz", "")
            if not dst.exists():
                rbp.gunzip_to(f, dst) if f.name.endswith(".gz") else shutil.copy(f, dst)
    tbl = Path(params["ambig_fname"]).name
    if not (inp / tbl).exists():
        shutil.copy(run / params["ambig_fname"], inp / tbl)
    io_topo = (run / "00_topoaa" / "io.json").read_text()
    psf = sorted(p.name for p in inp.glob("*.psf"))
    psf.sort(key=lambda n: io_topo.find(n.replace(".psf", "")))
    emio = json.loads((run / "05_emref" / "io.json").read_text())
    inputs = {}
    for idx, a in enumerate(emio["input"], start=1):
        inputs[idx] = (a["file_name"], int(a["seed"]))
    return params, dict(tbl=tbl, psf=psf), inputs


def make_input(params, names, idx, seed):
    from haddock.libs.libcns import (load_workflow_params, prepare_multiple_input,
                                     write_eval_line)

    p = dict(params)
    p.update(nemsteps=0)
    s = load_workflow_params(**p)
    s += write_eval_line("ambig_fname", names["tbl"])
    s += prepare_multiple_input([f"in_{idx}.pdb"], names["psf"])
    s += write_eval_line("seed", seed)
    s += "\n! Output structure\n" + write_eval_line("output_pdb_filename", f"emref_{idx}.pdb")
    s += write_eval_line("count", idx)
    s += write_eval_line("prot_segid_1", "A") + write_eval_line("prot_segid_2", "B")
    return s + energy_only_cns()


# --- energy-only reference -------------------------------------------------
# CNS ``minimize powell nstep=0`` does NOT do zero steps: Powell treats nstep=0
# as "no step limit" and minimises to convergence (verified from the CNS log:
# hundreds of cycles, 10626 DOF). So emref.cns with nemsteps=0 FULLY relaxes the
# input (bonds 400 -> 59 kcal/mol on flexref model 398) before writing its
# REMARKs -- it does not report energies for the input coordinates. Gate 1 needs
# "CNS energies for the SAME input coordinates" (STATS_PLAN 6). We therefore run
# emref.cns with its single unconditional minimisation removed; the two
# harmonic-restrained rounds are already skipped (guarded by ``nemsteps > 0``).
# Nothing else in emref.cns moves coordinates before print_coorheader: refx/refy/
# refz hold the (now unminimised) input and are restored at lines 346-348, so
# every printed term is evaluated on the input frame. The energy function,
# nbonds, dielectric and AIR scales are emref.cns verbatim -- only the
# coordinate-moving step is dropped.  [AI-written, unreviewed: AI-POLICY.md]
_UNCOND_MINI = "mini powell nstep=$nemsteps drop=10 nprint=10 end"


def energy_only_cns():
    txt = (REF_MODULE / "emref.cns").read_text()
    if txt.count(_UNCOND_MINI) != 1:
        raise RuntimeError(
            f"expected exactly one {_UNCOND_MINI!r} in emref.cns; the reference "
            "script changed -- re-check the energy-only parity derivation")
    return txt.replace(
        _UNCOND_MINI,
        "! parity: final minimisation removed -- energies on the INPUT coords")


def run_cns(d, idx):
    env = dict(MODULE=str(REF_MODULE), MODDIR=".", TOPPAR=str(TOPPAR))
    with open(d / f"emref_{idx}.inp") as fi, open(d / f"emref_{idx}.out", "w") as fo:
        rc = subprocess.call([str(CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT,
                             cwd=d, env=env)
    ok = rc == 0 and (d / f"emref_{idx}.pdb").exists()
    if ok:
        (d / f"emref_{idx}.out").unlink()
    return idx, ok


def cmd_ref(a):
    work = Path(a.work)
    params, names, inputs = setup(a.pair, work)
    run = Path(rbp.pair_row(a.pair)["haddock_run"]) / "03_flexref"
    d = work / "inputs"
    idxs = [i for i in sorted(inputs) if (run / f"{inputs[i][0]}.gz").exists()][: a.n]
    todo = [i for i in idxs if not (d / f"emref_{i}.pdb").exists()]
    for i in todo:
        rbp.gunzip_to(run / f"{inputs[i][0]}.gz", d / f"in_{i}.pdb")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        for i in todo:
            Path(f"emref_{i}.inp").write_text(make_input(params, names, i, inputs[i][1]))
    finally:
        os.chdir(cwd)
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda i: run_cns(d, i), todo))
    bad = [i for i, ok in res if not ok]
    (work / "models.txt").write_text("\n".join(str(i) for i in idxs) + "\n")
    print(f"ref {a.pair}: {len(todo)} CNS runs in {time.time() - t0:.0f}s, failed: {bad}")
    return 1 if bad else 0


def cmd_gpu(a):
    from haddock.modules.refinement.emref.gpu.engine import emref_terms
    from haddock.modules.sampling.rigidbody.gpu import cnsio

    work = Path(a.work)
    params, names, inputs = setup(a.pair, work)
    d = work / "inputs"
    gt = fxp.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                      device=a.device, fp64=not a.fp32)
    idxs = [int(v) for v in (work / "models.txt").read_text().split()]
    rows = []
    t0 = time.time()
    for i in idxs:
        f = d / f"emref_{i}.pdb"
        if not f.exists():
            continue
        cns = read_remarks(f)
        x = cnsio.read_pdb_coords(d / f"in_{i}.pdb", gt.ff.top.atoms)
        g = emref_terms(gt, x, inputs[i][1], fast_surface=not a.exact_surface)
        for t in TERMS:
            rows.append((a.pair, i, t, cns.get(t, float("nan")), g[t]))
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
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--exact-surface", action="store_true")
    a = ap.parse_args(argv)
    return {"ref": cmd_ref, "gpu": cmd_gpu}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
