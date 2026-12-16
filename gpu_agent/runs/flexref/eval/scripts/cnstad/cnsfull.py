"""Run the FULL reference flexref.cns (unmodified 2026.5.0 install, its toppar)
on one dev-pair model, from the model's own seletop start, with a chosen seed,
keeping the CNS log. Written by an AI agent; diagnostic, not a gate.

Purpose: (1) with the ORIGINAL seed it must reproduce the original flexref
model bit for bit (proves the harness = HADDOCK); (2) the log gives CNS's own
per-stage energies/temperatures, the CDIH (ssdihed) restraint count and the
flexible-segment selection, to compare with the GPU driver.

  cnsfull.py --pair P --model K --work DIR [--seed-offset 0] [--extra-at KEY:TEXT]
Refuses validation pairs. Never writes outside DIR.
"""
import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.sampling.rigidbody.gpu import parity as rbp

GA = Path("/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent")


def start_of(run, model):
    with gzip.open(run / "03_flexref" / f"flexref_{model}.pdb.gz", "rt") as fh:
        for line in fh:
            if "initial structure" in line:
                return Path(line.split("-", 1)[1].strip()).name
    raise SystemExit("no start remark")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--model", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the output names")
    ap.add_argument("--set", action="append", default=[],
                    help="override a flexref parameter, k=v (e.g. mdsteps_cool3=0)")
    ap.add_argument("--replace", action="append", default=[],
                    help="OLD|||NEW: replace the first occurrence of OLD in the recipe")
    ap.add_argument("--insert", action="append", default=[],
                    help="KEY|||TEXT: insert TEXT before the first line containing KEY")
    a = ap.parse_args()
    val = {l.strip() for l in open(GA / "panels/validation_pairs.txt") if l.strip()}
    if a.pair in val:
        sys.exit("refused: validation pair")
    work = Path(a.work)
    params, names, seeds = PAR.setup(a.pair, work)
    run = Path(rbp.pair_row(a.pair)["haddock_run"])
    d = work / "inputs"
    st = start_of(run, a.model)
    src = run / "01_rigidbody" / (st + ".gz")
    if not src.exists():
        src = run / "01_rigidbody" / st
    tag = f"full_{a.model}_s{a.seed_offset}{a.tag}"
    inp_pdb = d / f"start_{a.model}.pdb"
    if not inp_pdb.exists():
        if str(src).endswith(".gz"):
            rbp.gunzip_to(src, inp_pdb)
        else:
            shutil.copy(src, inp_pdb)
    seed = seeds[a.model] + a.seed_offset

    from haddock.libs.libcns import load_workflow_params, prepare_multiple_input, write_eval_line
    p = dict(params)
    for kv in a.set:
        k, v = kv.split("=", 1)
        p[k] = type(p[k])(v) if k in p and not isinstance(p[k], bool) else v
    p["log_level"] = "normal"
    import os
    cwd = os.getcwd()
    os.chdir(d)
    try:
        s = load_workflow_params(**p)
        s += write_eval_line("ambig_fname", names["tbl"])
        s += prepare_multiple_input([inp_pdb.name], names["psf"])
    finally:
        os.chdir(cwd)
    s += write_eval_line("seed", seed)
    s += "\n! Output structure\n" + write_eval_line("output_pdb_filename", f"{tag}.pdb")
    s += write_eval_line("count", a.model)
    s += write_eval_line("prot_segid_1", "A") + write_eval_line("prot_segid_2", "B")
    recipe = (PAR.REF_MODULE / "flexref.cns").read_text()
    for ins in a.insert:
        key, text = ins.split("|||", 1)
        i = recipe.index(key)
        recipe = recipe[:i] + text.replace("\\n", "\n") + "\n" + recipe[i:]
    for rep in a.replace:
        old, new = rep.split("|||", 1)
        if old not in recipe:
            sys.exit(f"--replace: {old!r} not in recipe")
        recipe = recipe.replace(old, new.replace("\\n", "\n"), 1)
    (d / f"{tag}.inp").write_text(s + recipe)
    env = dict(MODULE=str(PAR.REF_MODULE), MODDIR=".", TOPPAR=str(PAR.TOPPAR))
    with open(d / f"{tag}.inp") as fi, open(d / f"{tag}.out", "w") as fo:
        rc = subprocess.call([str(PAR.CNS_EXE)], stdin=fi, stdout=fo,
                             stderr=subprocess.STDOUT, cwd=d, env=env)
    print(f"{tag}: rc {rc}, start {st}, seed {seed}, out {d / (tag + '.out')}")
    if a.seed_offset == 0 and (d / f"{tag}.pdb").exists() and not a.set and not a.insert and not a.replace:
        o = PAR.read_remarks(run / "03_flexref" / f"flexref_{a.model}.pdb.gz")
        n = PAR.read_remarks(d / f"{tag}.pdb")
        same = all(abs(o[k] - n[k]) < 1e-9 for k in ("score", "air", "vdw", "elec", "bonds"))
        print(f"reproduces original flexref_{a.model}: {same}  "
              f"(score {o['score']} vs {n['score']})")


if __name__ == "__main__":
    main()
