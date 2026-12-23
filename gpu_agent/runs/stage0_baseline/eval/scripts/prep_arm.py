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

Each io.json is verified in a private temporary file before publication.
Requires same-directory hard links. The config is published last. A failed
preparation leaves its reserved run directory ineligible for reuse.
Writes OUT/ (the run directory) and OUT/../arm.cfg (the extend-run config).
Usage: prep_arm.py --pair P --arm A --offset N --out DIR [--nmodels K]
"""
import argparse
from contextlib import ExitStack
import csv
import os
import re
import shutil
import stat
import sys
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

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
    with (GA / "panels/pair_index.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["pair"] == pair]
    if len(rows) != 1:
        sys.exit(f"expected exactly one entry for {pair} in pair_index.csv")
    return rows[0]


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
    return jsonpickle.decode(Path(f).read_text(), keys=False)


def describe(path):
    try:
        meta = path.lstat()
    except OSError as exc:
        return f"{path} stat_errno={exc.errno}"
    return (f"{path} uid={meta.st_uid} gid={meta.st_gid} "
            f"mode={stat.S_IMODE(meta.st_mode):04o} dev={meta.st_dev} ino={meta.st_ino}")


def diagnose(exc, operation, dest, tmp=None):
    print(f"prep_arm host={os.uname().nodename} uid={os.geteuid()} gid={os.getegid()} "
          f"operation={operation} errno={exc.errno} target={describe(dest)} "
          f"parent={describe(dest.parent)}" +
          (f" temporary={describe(tmp)}" if tmp else ""), file=sys.stderr)


def rollback_link(dest, created):
    """On failure undo only a publication that still names our inode."""
    try:
        if os.path.samestat(dest.lstat(), created):
            dest.unlink()
    except FileNotFoundError:
        pass


def publish(dest, payload, rollback, verify=None):
    """Write once to a fresh inode. A same-directory link never replaces a file."""
    tmp = None
    operation = "create"
    try:
        with NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", delete=False) as fh:
            tmp = Path(fh.name)
            created = os.fstat(fh.fileno())
            operation = "write"
            fh.write(payload)
            fh.flush()
            operation = "fsync"
            os.fsync(fh.fileno())
            operation = "close"
        operation = "readback"
        data = tmp.read_bytes()
        if data != payload or not os.path.samestat(tmp.lstat(), created):
            raise ValueError(f"readback mismatch for {dest}")
        if verify is not None:
            verify(data)
        operation = "publish"
        os.link(tmp, dest)
        rollback.callback(rollback_link, dest, created)
    except OSError as exc:
        diagnose(exc, operation, dest, tmp)
        raise
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                diagnose(exc, "cleanup", dest, tmp)
                raise


def selection(io, upstream):
    """Snapshot selected order, integer seeds and aliases into the input list."""
    inputs = {id(m): i for i, m in enumerate(io.get("input", []))}
    rows = []
    seen = set()
    for model in io["output"]:
        name = getattr(model, "file_name", None)
        if (not isinstance(name, str) or not name.removesuffix(".gz")
                or Path(name).name != name or any(c in name for c in "\t\r\n")
                or getattr(model, "path", None) != str(upstream)):
            raise ValueError("unexpected selected model path")
        key = name.removesuffix(".gz")
        if key in (".", "..", "params.cfg", "io.json"):
            raise ValueError("reserved model name")
        if key in seen:
            raise ValueError(f"duplicate selected model {key}")
        seen.add(key)
        seed = getattr(model, "seed", None)
        if not re.fullmatch(r"[+-]?[0-9]+", str(seed)):
            raise ValueError(f"missing or invalid seed for {name}")
        rows.append((name, int(seed), inputs.get(id(model))))
    if not rows:
        raise ValueError("empty selection")
    return rows


def publish_io(dest, io, rollback, expected=None):
    def verify(data):
        restored = jsonpickle.decode(data.decode(), keys=False)
        if not isinstance(restored, dict) or restored.keys() != io.keys():
            raise ValueError(f"invalid metadata in {dest}")
        if expected is not None:
            upstream, rows = expected
            if (selection(restored, upstream) != rows or
                    any(type(m.seed) is not int for m in restored["output"])):
                raise ValueError(f"changed models, seeds or references in {dest}")

    payload = jsonpickle.encode(io, indent=4, keys=False).encode()
    publish(dest, payload, rollback, verify)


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

    prepare(a, pair_row(a.pair))


def prepare(a, row):
    orig = Path(row["haddock_run"]).resolve(strict=True)
    work = Path(row["work_dir"]).resolve(strict=True)
    out = Path(a.out).absolute()
    if (out != out.resolve() or GA not in out.parents
            or orig in out.parents or work in out.parents):
        sys.exit("expected a private output under gpu_agent/ outside the reference")
    if os.path.lexists(out):
        sys.exit(f"{out} exists; refusing to overwrite")

    stepmap = ARMS[a.arm]
    rp = Repointer(orig, out, stepmap)
    upstream = "03_flexref" if a.arm == "emref_only" else "01_rigidbody"
    seletop = next(k for k in stepmap if k.endswith("seletop"))
    sel = load(orig / seletop / "io.json")
    if a.arm == "flexref_short":
        if not 0 < a.nmodels <= len(sel["output"]):
            raise ValueError("requested model count unavailable")
        sel["output"] = sel["output"][:a.nmodels]
    original = selection(sel, orig / upstream)
    seeds = [(name, seed + a.offset, alias) for name, seed, alias in original]
    needed = {name.removesuffix(".gz") for name, _, _ in seeds}

    cfg = (work / "docking.cfg").read_text()
    tbl = Path(re.search(r'ambig_fname\s*=\s*"([^"]+)"', cfg).group(1)).name
    if not tbl or tbl in (".", "..", "seeds_in.tsv", "arm.cfg", out.name):
        raise ValueError("invalid restraint table name")
    for name in (tbl, "seeds_in.tsv", "arm.cfg"):
        if os.path.lexists(out.parent / name):
            sys.exit(f"{out.parent / name} exists; refusing to overwrite")
    head = f'mode = "local"\nncores = {a.ncores}\n\n'
    if a.arm == "flexref_end":
        body = section_text(cfg, "flexref")
    elif a.arm == "emref_only":
        body = section_text(cfg, "emref", only=True)
    else:
        body = section_text(cfg, "flexref", only=True) + "debug = true\n"

    # Reserve a new attempt. Leave an interrupted directory ineligible for
    # reuse. Never erase an existing tree or a concurrent publisher's files.
    try:
        out.mkdir(mode=0o700, parents=True)
    except OSError as exc:
        diagnose(exc, "mkdir", out)
        raise
    with ExitStack() as rollback:
        for old, new in stepmap.items():
            src, dst = orig / old, out / new
            dst.mkdir()
            copied = set()
            for f in sorted(src.iterdir()):
                if f.name == "io.json":
                    continue
                base = f.name.removesuffix(".gz")
                if f.name != "params.cfg":
                    if old == "01_rigidbody" and base not in needed:
                        continue
                    if old == "03_flexref" and not base.startswith("flexref_"):
                        continue
                if old == upstream and base in needed:
                    if base in copied:
                        raise ValueError(f"ambiguous upstream model {base}")
                    copied.add(base)
                shutil.copy2(f, dst / f.name)
            if old == upstream and copied != needed:
                raise ValueError(f"missing {len(needed - copied)} selected upstream models")

            io = sel if old == seletop else load(src / "io.json")
            rp.seen.clear()
            rp.walk(io)
            expected = None
            if old == seletop:
                # All output names are unique. Assign through shared objects
                # once, including integer conversion for the zero-offset arm.
                for model, (_, seed, _) in zip(io["output"], seeds, strict=True):
                    model.seed = seed
                expected = (out / stepmap[upstream], seeds)
            publish_io(dst / "io.json", io, rollback, expected)

        (out / "data").mkdir()
        for old, new in stepmap.items():
            if (orig / "data" / old).is_dir():
                shutil.copytree(orig / "data" / old, out / "data" / new)

        table = "model\tseed\n" + "".join(f"{name}\t{seed}\n" for name, seed, _ in seeds)
        publish(out.parent / tbl, (work / tbl).read_bytes(), rollback)
        publish(out.parent / "seeds_in.tsv", table.encode(), rollback)
        # The config is the last item published. No launch on an incomplete prep.
        publish(out.parent / "arm.cfg", (head + body).encode(), rollback)
        rollback.pop_all()
    print(f"prepared {out}: {rp.n} paths repointed, {len(seeds)} models, "
          f"seed offset {a.offset}, first seeds {[(n, s) for n, s, _ in seeds[:3]]}")


if __name__ == "__main__":
    main()
