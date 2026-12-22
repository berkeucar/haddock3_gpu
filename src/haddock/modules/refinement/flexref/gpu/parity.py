"""Gate-1 parity harness for the GPU flexref energy terms.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

"GPU energies vs CNS energies for the same input coordinates" (STATS_PLAN §6):

* ref: CNS (the unmodified 2026.5.0 install, its toppar, the HADDOCK input
  generator, the model's own seed) runs ``flexref.cns`` on an ORIGINAL flexref
  model of a dev pair with ``nemsteps = 0`` and all MD step counts 0, so no
  coordinate is changed before the final-energy section; one ``noe`` statement
  is inserted before that section to restore the soft-square parameters a real
  run has at that point (cool3 retains the cool2 switches and ends at the
  cool3 asymptotes). CNS then writes its REMARKs
  (energies, AIR, BSA, desolvation, HADDOCK score) for exactly the input
  coordinates. ``coor orient`` happens after the REMARKs, so the REMARKs refer
  to the frame of the input file.
* gpu: the same terms from ``energy.py`` (bonded, intermolecular vdw/elec,
  AIR with the CNS partition of the seed) and the rigidbody stage's GPU
  surface code (BSA, desolvation), on the coordinates of the input file.

    python -m haddock.modules.refinement.flexref.gpu.parity ref --pair P --work D --n 120 --jobs 8
    python -m haddock.modules.refinement.flexref.gpu.parity gpu --pair P --work D --out parity_P.csv

Output columns: pair,model,term,cns,gpu; terms bonds angles improper dihe vdw
elec air desolv bsa score.
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from haddock.modules.sampling.rigidbody.gpu import parity as rbp
from . import schedule

REF_HADDOCK = rbp.REF_HADDOCK
REF_MODULE = REF_HADDOCK / "modules" / "refinement" / "flexref" / "cns"
TOPPAR = rbp.TOPPAR
CNS_EXE = rbp.CNS_EXE
TERMS = ("bonds", "angles", "improper", "dihe", "vdw", "elec", "air", "desolv", "bsa", "score")
FINAL_KEY = "{* ======================= calculate free molecules internal energy *}"


def read_remarks(path, *, expected=None):
    out = {}

    def put(key, value):
        if key in out:
            raise ValueError(f"{path}: duplicate {key} remark")
        out[key] = value

    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("REMARK energies:"):
                f = [float(v) for v in line.split(":", 1)[1].split(",")]
                for k, i in (("total", 0), ("bonds", 1), ("angles", 2), ("improper", 3),
                             ("dihe", 4), ("vdw", 5), ("elec", 6), ("air", 7), ("cdih", 8)):
                    put(k, f[i])
            elif line.startswith("REMARK Desolvation energy:"):
                put("desolv", float(line.split(":")[1]))
            elif line.startswith("REMARK buried surface area:"):
                put("bsa", float(line.split(":")[1]))
            elif line.startswith("REMARK HADDOCK score:"):
                put("score", float(line.split(":")[1]))
            elif line.startswith("REMARK initial structure"):
                put("start", line.split("-", 1)[1].strip())
    if expected is not None and out.get("start") != expected:
        raise ValueError(f"{path}: CNS output does not match parity input {expected}")
    return out


def setup(pair, work):
    """Copy the original run's flexref inputs into work/inputs (read-only use
    of the reference). Returns (params, names, seeds{model: seed})."""
    from haddock.gear.config import load as load_cfg

    run = Path(rbp.pair_row(pair)["haddock_run"])
    inp = Path(work) / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(run / "03_flexref" / "params.cfg")["final_cfg"]
    params = dict(cfg[[k for k in cfg if k.startswith("flexref")][0]])
    for f in sorted((run / "00_topoaa").iterdir()):
        if f.name.endswith((".psf.gz", ".psf")):
            dst = inp / f.name.replace(".gz", "")
            if not dst.exists():
                rbp.gunzip_to(f, dst)
    tbl = Path(params["ambig_fname"]).name
    if not (inp / tbl).exists():
        shutil.copy(run / params["ambig_fname"], inp / tbl)
    io = (run / "00_topoaa" / "io.json").read_text()
    psf = sorted(p.name for p in inp.glob("*.psf"))
    psf.sort(key=lambda n: io.find(n.replace(".psf", "")))   # receptor, peptide
    seeds = {}
    for o in json.loads((run / "03_flexref" / "io.json").read_text())["output"]:
        seeds[int(o["file_name"].split("_")[1].split(".")[0])] = int(o["seed"])
    return params, dict(tbl=tbl, psf=psf), seeds


def _reference_noe(params):
    """Restore the last enabled CNS script's settings on fixed coordinates.

    Derive these independently of the GPU schedule. With no MD, leave
    read_data.cns untouched. Only cool3 can mutate a zero cool3 scale.
    """
    for stage, switch, asym in (("cool3", "cool2", "cool3"), ("cool2", "cool1", "cool2"),
                                ("cool1", "hot", "cool1"), ("rigid", "hot", "hot")):
        if int(params[f"mdsteps_{stage}"]) > 0:
            break
    else:
        return ""
    lines = []
    if stage == "cool3":
        for kind in ("ambig", "unambig", "hbond"):
            if float(params[f"{kind}_cool3"]) == 0:
                lines.append(f"evaluate ($Data.{kind}_cool3 = 0.000001)")
    lines.append("noe")
    for cls in ("ambi", "dist", "hbon"):
        for key, suffix, cmd in (("rswi", switch, "rswitch"), ("mrswi", switch, "mrswitch"),
                                 ("asy", asym, "asym"), ("masy", asym, "masym")):
            lines.append(f"    {cmd} {cls} {params[key + '_' + suffix]}")
    return "\n".join([*lines, "end", ""])


def _scoring_air(params):
    """flexref.cns resets class scales only, retaining the NOE potential."""
    stages = schedule.build_schedule(params)
    scale = float(params["ambig_cool3"])
    if not stages:
        return scale, 1., 2., 1., -0.1
    if stages[-1].name == "cool3" and scale == 0:
        scale = schedule.KFLOOR
    last = stages[-1].cycles[-1]
    return scale, last.rsw, last.asy, last.mrsw, last.masy


def make_input(params, names, model, seed):
    from haddock.libs.libcns import load_workflow_params, prepare_multiple_input, write_eval_line

    p = dict(params)
    p.update(nemsteps=0, mdsteps_rigid=0, mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0)
    s = load_workflow_params(**p)
    s += write_eval_line("ambig_fname", names["tbl"])
    s += prepare_multiple_input([f"in_{model}.pdb"], names["psf"])
    s += write_eval_line("seed", seed)
    s += "\n! Output structure\n" + write_eval_line("output_pdb_filename", f"flexref_{model}.pdb")
    s += write_eval_line("count", model)
    s += write_eval_line("prot_segid_1", "A") + write_eval_line("prot_segid_2", "B")
    recipe = (REF_MODULE / "flexref.cns").read_text()
    i = recipe.index(FINAL_KEY)
    return s + recipe[:i] + _reference_noe(params) + recipe[i:]


def run_cns(d, model):
    env = dict(MODULE=str(REF_MODULE), MODDIR=".", TOPPAR=str(TOPPAR))
    with open(d / f"flexref_{model}.inp") as fi, open(d / f"flexref_{model}.out", "w") as fo:
        rc = subprocess.call([str(CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT,
                             cwd=d, env=env)
    ok = rc == 0 and (d / f"flexref_{model}.pdb").exists()
    if ok:
        (d / f"flexref_{model}.out").unlink()
    return model, ok


def cmd_ref(a):
    work = Path(a.work)
    params, names, seeds = setup(a.pair, work)
    run = Path(rbp.pair_row(a.pair)["haddock_run"]) / "03_flexref"
    d = work / "inputs"
    lo, hi, st = (int(v) for v in a.models.split(":"))
    models = [m for m in range(lo, hi + 1, st) if (run / f"flexref_{m}.pdb.gz").exists()][: a.n]
    todo = [m for m in models if not (d / f"flexref_{m}.pdb").exists()]
    for m in todo:
        rbp.gunzip_to(run / f"flexref_{m}.pdb.gz", d / f"in_{m}.pdb")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        for m in todo:
            Path(f"flexref_{m}.inp").write_text(make_input(params, names, m, seeds[m]))
    finally:
        os.chdir(cwd)
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda m: run_cns(d, m), todo))
    bad = [m for m, ok in res if not ok]
    (work / "models.txt").write_text("\n".join(str(m) for m in models) + "\n")
    print(f"ref {a.pair}: {len(todo)} CNS runs in {time.time() - t0:.0f}s, failed: {bad}")
    # sanity: rotation-invariant terms should equal the original REMARKs up
    # to the 3-decimal rounding of the written coordinates
    for m in models[:3]:
        o, n = read_remarks(run / f"flexref_{m}.pdb.gz"), read_remarks(d / f"flexref_{m}.pdb")
        print(f"  model {m}: orig vs rescored " + ", ".join(
            f"{k} {o.get(k)}/{n.get(k)}" for k in ("air", "vdw", "elec", "bonds", "bsa", "score")))
    return 1 if bad else 0


def _read_ambiguous(tbl, atoms):
    """Distinguish an explicitly empty class from an unparsed input."""
    from haddock.modules.sampling.rigidbody.gpu import cnsio

    rest = cnsio.read_tbl(tbl, atoms)
    for number, record in enumerate(rest, 1):
        if not len(record.sel1) or not len(record.sel2):
            raise ValueError(f"unmatched endpoint in restraint assignment {number}")
    if not rest:
        if cnsio._strip_comments(Path(tbl).read_text()).strip():
            raise ValueError("no recognized assignments in nonempty restraint table")
        warnings.warn("Empty restraint table, cross-validation disabled", stacklevel=2)
    return rest


class GPUTerms:
    """The Gate-1 terms for one system, from energy.py + the rigidbody surface."""

    def __init__(self, psfs, tbl, params, device="cuda", fp64=True, toppar=None):
        import torch

        from haddock.modules.sampling.rigidbody.gpu import cnsio
        from haddock.modules.sampling.rigidbody.gpu import solvation_ref as sr
        from haddock.modules.sampling.rigidbody.gpu.energy_gpu import RigidScorer

        from . import energy as E
        from . import forcefield as F
        from .velocity import RestraintPartition

        self.torch = torch
        self.dt = torch.float64 if fp64 else torch.float32
        self.dev = torch.device(device)
        tp = Path(toppar) if toppar else TOPPAR
        ff = F.build(psfs, tp)
        self.ff = ff
        nb, fix = cnsio.read_oplsx(tp / "protein-allhdg5-4.param")
        ut, A, B, A14, B14 = F.lj_tables14(ff.top.atoms.type, nb, fix)
        ti = np.array([ut.index(t.upper()) for t in ff.top.atoms.type])
        eps = float(params.get("epsilon", 1.0))
        dielec = params.get("dielec", "rdie")
        if dielec == "rdie":          # flexref: r-dependent dielectric, switched
            elec_mode = "rdie_switch"
        elif dielec == "cdie":        # emref: constant dielectric, shifted
            elec_mode = "cdie_shift"
        else:
            raise NotImplementedError(f"dielec={dielec!r} (only rdie or cdie)")
        self.fft = E.ForceFieldTorch(ff, A, B, A14, B14, ti, device=device, dtype=self.dt,
                                     nb=E.NBSettings(eps=eps, elec_mode=elec_mode))
        self.rest = _read_ambiguous(tbl, ff.top.atoms)
        self.partition = RestraintPartition(params, len(self.rest))
        self.air = E.AIR(self.rest, device=device, dtype=self.dt)
        seg = np.array(ff.top.atoms.segid)
        self.seg = seg
        ia, ib = np.nonzero(seg == "A")[0], np.nonzero(seg == "B")[0]
        if len(ia) + len(ib) != len(seg):
            raise NotImplementedError("exactly two segments A and B supported")
        rad = sr.surface_radii(ti, A, B)
        asp = sr.asp_cns(ff.top.atoms)
        self.surf = RigidScorer(ia, ib, ti, ff.top.atoms.charge, A, B, [], rad, asp,
                                device=device, dtype=self.dt)
        self.chains = [torch.as_tensor(ia, device=self.dev), torch.as_tensor(ib, device=self.dev)]
        self.p = params
        self.w = {k: float(params[f"w_{k}"]) for k in ("vdw", "elec", "air", "bsa", "desolv")}

    def active(self, seed):
        """Recreate the model's working set for emref or scoring."""
        return self.partition.draw(seed)[0]

    def terms(self, x, seed, fast_surface=False):
        """Gate-1 terms of one model. fast_surface: surface.bsa_desolv (same
        values, exact shortcut; t_surface.py) instead of the scorer's own."""
        torch = self.torch
        X = torch.as_tensor(x[None], device=self.dev, dtype=self.dt)
        b = self.fft.bonded(X)
        pairs = self.fft.pair_list(X[0])
        i, j, _ = pairs
        inter = torch.as_tensor(self.seg[i.cpu().numpy()] != self.seg[j.cpu().numpy()],
                                device=self.dev).to(self.dt)
        vdw, elec = self.fft.nonbonded(X, pairs, inter, inter)
        act = torch.as_tensor(self.active(seed)[None], device=self.dev)
        scale, rsw, asym, mrsw, masym = _scoring_air(self.p)
        air = self.air.energy(X, act, scale, rsw=rsw, asym=asym, mrsw=mrsw,
                              masym=masym, ceiling=1000.0)
        if fast_surface:
            from .surface import bsa_desolv
            bsa, desolv = bsa_desolv(self.surf, X[0], self.chains)
        else:
            bsa, desolv = self.surf.bsa_desolv(X[0], self.chains)
        g = dict(bonds=b["bond"], angles=b["angle"], improper=b["impr"], dihe=b["dihe"],
                 vdw=vdw, elec=elec, air=air, bsa=bsa, desolv=desolv)
        g = {k: float(v.reshape(-1)[0]) for k, v in g.items()}
        g["score"] = sum(self.w[k] * g[k] for k in self.w)
        return g


def cmd_gpu(a):
    from haddock.modules.sampling.rigidbody.gpu import cnsio

    work = Path(a.work)
    params, names, seeds = setup(a.pair, work)
    d = work / "inputs"
    gt = GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params, device=a.device,
                  fp64=not a.fp32)
    models = [int(v) for v in (work / "models.txt").read_text().split()]
    rows = []
    t0 = time.time()
    for m in models:
        f = d / f"flexref_{m}.pdb"
        cns = read_remarks(f, expected=f"in_{m}.pdb")
        x = cnsio.read_pdb_coords(d / f"in_{m}.pdb", gt.ff.top.atoms)
        g = gt.terms(x, seeds[m])
        for t in TERMS:
            rows.append((a.pair, m, t, cns.get(t, float("nan")), g[t]))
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
    ap.add_argument("--models", default="1:400:3")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args(argv)
    return {"ref": cmd_ref, "gpu": cmd_gpu}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
