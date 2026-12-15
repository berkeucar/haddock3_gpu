#!/usr/bin/env python3
"""Build a HADDOCK3 --extend-run directory for one stage0 cpu_reseed arm.

Written by an AI agent (stage0_baseline); not yet reviewed by a human.

Nothing is run or written inside the original run: the needed step folders are
copied into OUT, every io.json is decoded with jsonpickle (as HADDOCK does),
its absolute paths are repointed at the copy, seeds of the models handed to
the next module get +OFFSET, and it is re-encoded with jsonpickle.

Arms (original step folders -> new step folders):
  flexref_end   00_topoaa, 01_rigidbody (the 400 selected models), 02_seletop
                -> then [flexref] ... to the end of docking.cfg (03_flexref, ...)
  emref_only    00_topoaa, 03_flexref, 04_seletop -> 00, 01_flexref, 02_seletop
                -> then [emref] only (03_emref)
  flexref_short like flexref_end, but seletop keeps only the first --nmodels
                models and only [flexref] runs (with debug = true, so the CNS
                .inp files stay on disk for the seed check)

Writes OUT/ (the run directory) and OUT/../arm.cfg (the extend-run config).
Usage: prep_arm.py --pair P --arm A --offset N --out DIR [--nmodels K]
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path, PurePosixPath

import jsonpickle

GA = Path(__file__).resolve().parents[4]
ARMS = {
    "flexref_end": {"00_topoaa": "00_topoaa", "01_rigidbody": "01_rigidbody",
                    "02_seletop": "02_seletop"},
    "flexref_short": {"00_topoaa": "00_topoaa", "01_rigidbody": "01_rigidbody",
                      "02_seletop": "02_seletop"},
    "emref_only": {"00_topoaa": "00_topoaa", "03_flexref": "01_flexref",
                   "04_seletop": "02_seletop"},
}


def pair_row(pair):
    for r in csv.DictReader(open(GA / "panels" / "pair_index.csv")):
        if r["pair"] == pair:
            return r
    sys.exit(f"pair {pair} not in pair_index.csv")


class Repointer:
    """Rewrite path/full_name/rel_path of every Persistent reachable from an
    io.json, mapping original step folders to new ones."""

    def __init__(self, orig_run, new_run, stepmap):
        self.orig = str(orig_run)
        self.new = str(new_run)
        self.stepmap = stepmap
        self.seen = set()
        self.n = 0

    def map_abs(self, p):
        p = str(p)
        if not p.startswith(self.orig + "/"):
            return p
        rest = p[len(self.orig) + 1:].split("/")
        if rest[0] in self.stepmap:
            rest[0] = self.stepmap[rest[0]]
        elif rest[0] == "data" and len(rest) > 1 and rest[1] in self.stepmap:
            rest[1] = self.stepmap[rest[1]]
        return "/".join([self.new] + rest)

    def map_rel(self, p):
        parts = list(PurePosixPath(p).parts)
        for i, x in enumerate(parts):
            if x in self.stepmap:
                parts[i] = self.stepmap[x]
        return type(p)(*parts)

    def walk(self, o):
        if id(o) in self.seen or o is None or isinstance(o, (str, int, float, bool)):
            return
        self.seen.add(id(o))
        if isinstance(o, dict):
            for v in o.values():
                self.walk(v)
        elif isinstance(o, (list, tuple, set)):
            for v in o:
                self.walk(v)
        elif hasattr(o, "__dict__"):
            d = vars(o)
            if isinstance(d.get("path"), str):
                o.path = self.map_abs(o.path)
                if isinstance(d.get("full_name"), str):
                    o.full_name = self.map_abs(o.full_name)
                self.n += 1
            if isinstance(d.get("rel_path"), PurePosixPath):
                o.rel_path = self.map_rel(o.rel_path)
            if isinstance(d.get("restr_fname"), (str, PurePosixPath)) and d["restr_fname"]:
                rf = d["restr_fname"]
                o.restr_fname = self.map_rel(PurePosixPath(rf)) if isinstance(rf, str) \
                    else self.map_rel(rf)
                if isinstance(rf, str):
                    o.restr_fname = str(o.restr_fname)
            for v in d.values():
                self.walk(v)


def load(f):
    return jsonpickle.decode(Path(f).read_text())


def save(obj, f):
    Path(f).write_text(jsonpickle.encode(obj, indent=4))


def section_text(cfg_text, first, only=False):
    """Text of docking.cfg from section [first] on (or just that section)."""
    lines = cfg_text.splitlines()
    starts = [i for i, l in enumerate(lines) if re.match(r"^\[\w+\]\s*$", l)]
    i0 = next(i for i in starts if lines[i].strip() == f"[{first}]")
    if only:
        nxt = [i for i in starts if i > i0]
        i1 = nxt[0] if nxt else len(lines)
        body = lines[i0:i1]
        # drop the trailing comment banner that belongs to the next section
        while body and (body[-1].startswith("#") or not body[-1].strip()):
            body.pop()
        return "\n".join(body) + "\n"
    return "\n".join(lines[i0:]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--offset", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nmodels", type=int, default=10)
    ap.add_argument("--ncores", type=int, default=10)
    a = ap.parse_args()

    row = pair_row(a.pair)
    orig = Path(row["haddock_run"]).resolve()
    work = Path(row["work_dir"]).resolve()
    out = Path(a.out).resolve()
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    if str(out).startswith(str(orig)) or not str(out).startswith(str(GA)):
        sys.exit("output must be under gpu_agent/")
    stepmap = ARMS[a.arm]
    rp = Repointer(orig, out, stepmap)
    seletop_old = [k for k in stepmap if k.endswith("seletop")][0]

    # the models seletop passes on decide which upstream files are needed
    sel = load(orig / seletop_old / "io.json")
    if a.arm == "flexref_short":
        sel["output"] = sel["output"][: a.nmodels]
    needed = {m.file_name for m in sel["output"]}

    out.mkdir(parents=True)
    for old, new in stepmap.items():
        src, dst = orig / old, out / new
        dst.mkdir()
        for f in sorted(src.iterdir()):
            base = f.name[:-3] if f.name.endswith(".gz") else f.name
            if f.name in ("io.json", "params.cfg"):
                pass
            elif old == "01_rigidbody" and base not in needed:
                continue
            elif old == "03_flexref" and not base.startswith("flexref_"):
                continue
            shutil.copy2(f, dst / f.name)
        if old == seletop_old:
            io = sel
        else:
            io = load(src / "io.json")
        rp.seen = set()  # ids are only unique among live objects
        rp.walk(io)
        save(io, dst / "io.json")
    # input data (restraint tables) of the copied steps
    (out / "data").mkdir()
    for old, new in stepmap.items():
        if (orig / "data" / old).is_dir():
            shutil.copytree(orig / "data" / old, out / "data" / new)

    # reseed: +offset on the models seletop hands to the next module. Some
    # outputs are the same objects as inputs (jsonpickle back-references):
    # count each object once.
    io = load(out / stepmap[seletop_old] / "io.json")
    done, seeds = set(), []
    for m in io["output"]:
        if id(m) not in done:
            done.add(id(m))
            m.seed = int(m.seed) + a.offset
        seeds.append((m.file_name, m.seed))
    save(io, out / stepmap[seletop_old] / "io.json")
    with open(out.parent / "seeds_in.tsv", "w") as fh:
        fh.write("model\tseed\n")
        for fn, s in seeds:
            fh.write(f"{fn}\t{s}\n")

    # extend-run config: global execution params + the remaining modules
    cfg = (work / "docking.cfg").read_text()
    tbl = Path(re.search(r'ambig_fname\s*=\s*"([^"]+)"', cfg).group(1)).name
    shutil.copy2(work / tbl, out.parent / tbl)
    head = f'mode = "local"\nncores = {a.ncores}\n\n'
    if a.arm == "flexref_end":
        body = section_text(cfg, "flexref")
    elif a.arm == "emref_only":
        body = section_text(cfg, "emref", only=True)
    else:
        body = section_text(cfg, "flexref", only=True) + "debug = true\n"
    (out.parent / "arm.cfg").write_text(head + body)
    print(f"prepared {out}: {rp.n} paths repointed, {len(seeds)} models, "
          f"seed offset {a.offset}, first seeds {seeds[:3]}")


if __name__ == "__main__":
    main()
