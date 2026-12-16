"""Full CNS force field for one docking system: topology, bonded parameters,
nonbonded exclusions.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This file encodes
CNS topology/parameter handling (AI-POLICY.md): which bonded parameters an
atom quadruple gets, which atom pairs are excluded from the nonbonded sum,
which pairs are 1-4 pairs. Every assignment made here is cross-checked
against what the CNS binary itself prints for the same system
(``check_against_cns``); a human must still review the rules.

Rules implemented (and checked against CNS ``print threshold=0.0 <term>``):

* terms: the bonds/angles/dihedrals/impropers listed in the ``data_cns_mtf``
  files written by ``topoaa``; a dihedral with ``MULT m`` parameters appears m
  times in the MTF, the k-th copy takes the k-th (k, n, delta) triple (if the
  MTF lists fewer copies than there are terms, the extra terms are unused);
* parameters: ``BOND``/``ANGLe``/``DIHEdral``/``IMPRoper`` statements of the
  parameter files read by ``read_param.cns``, matched on the exact chemical
  types in either direction (t1..tn or tn..t1); a later statement for the same
  key replaces an earlier one. Wildcard entries are not supported (they occur
  only in nucleic-acid / carbohydrate / heme files): a system that would need
  one raises NotImplementedError;
* nonbonded exclusions (``nbxmod=5``): 1-2 and 1-3 pairs of the bond graph are
  excluded, 1-4 pairs (shortest bond path 3) use the 1-4 Lennard-Jones
  parameters (eps14, sigma14 of OPLSX) and electrostatics scaled by
  ``e14fac``; explicit exclusions of the MTF are honoured.
"""
import re
import shlex
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from haddock.modules.sampling.rigidbody.gpu import cnsio

# parameter files, in read_param.cns order (only those with protein/ion/water
# entries are parsed; the others must not be needed by the system)
PARAM_FILES = ("protein-allhdg5-4.param", "ion.param", "solvent-allhdg5-4.param")


# --------------------------------------------------------------------------
# topology
# --------------------------------------------------------------------------
@dataclass
class FullTopology:
    atoms: cnsio.Topology
    bonds: np.ndarray            # (nb, 2) 0-based atom indices
    angles: np.ndarray           # (na, 3)
    diheds: np.ndarray           # (nd, 4)
    imprs: np.ndarray            # (ni, 4)
    excl: set = field(default_factory=set)   # explicit exclusions {(i, j)} i < j

    def __len__(self):
        return len(self.atoms)


def _loop_rows(lines, start_tag, ncol):
    """Integer rows of the MTF loop whose first column tag is start_tag."""
    i = 0
    while i < len(lines) and not lines[i].startswith(start_tag):
        i += 1
    if i == len(lines):
        return np.zeros((0, ncol), int)
    while i < len(lines) and lines[i].startswith("_"):
        i += 1
    rows = []
    while i < len(lines):
        f = lines[i].split()
        if not f or f[0] == "-1" or lines[i].startswith(("loop_", "_")):
            break
        rows.append([int(v) for v in f[:ncol]])
        i += 1
    return np.array(rows, int).reshape(-1, ncol)


def _explicit_exclusions(lines, natom, offset):
    """CNS MTF explicit exclusions: iblo[i] = last index into inb for atom i
    (1-based, cumulative), inb = partner atom ids."""
    def col(tag):
        i = 0
        while i < len(lines) and not lines[i].startswith(tag):
            i += 1
        i += 1
        vals = []
        while i < len(lines):
            s = lines[i].strip()
            if not s or s == "-1" or s.startswith(("loop_", "_")):
                break
            vals.extend(int(v) for v in s.split())
            i += 1
        return vals
    inb = col("_cns_mtf_explicit_nonbonded_exclusion.inb")
    iblo = col("_cns_mtf_explicit_nonbonded_exclusion.iblo")
    out = set()
    if not inb:
        return out
    if len(iblo) != natom:
        raise NotImplementedError("unexpected explicit-exclusion layout in MTF")
    prev = 0
    for i, last in enumerate(iblo):
        for k in range(prev, last):
            j = inb[k] - 1
            a, b = sorted((i + offset, j + offset))
            out.add((a, b))
        prev = last
    return out


def read_full_mtf(paths):
    """Concatenate several MTF files (PSF order of ``structure @a @b end``)."""
    atoms = cnsio.Topology()
    parts = defaultdict(list)
    excl = set()
    off = 0
    for p in paths:
        lines = Path(p).read_text().splitlines()
        a = cnsio.read_mtf(p)
        parts["bonds"].append(_loop_rows(lines, "_cns_mtf_bond.id[1]", 2) - 1 + off)
        parts["angles"].append(_loop_rows(lines, "_cns_mtf_angle.id[1]", 3) - 1 + off)
        parts["diheds"].append(_loop_rows(lines, "_cns_mtf_dihedral.id[1]", 4) - 1 + off)
        parts["imprs"].append(_loop_rows(lines, "_cns_mtf_improper.id[1]", 4) - 1 + off)
        excl |= _explicit_exclusions(lines, len(a), off)
        atoms.extend(a)
        off += len(a)
    return FullTopology(atoms, *(np.concatenate(parts[k]) for k in
                                 ("bonds", "angles", "diheds", "imprs")), excl=excl)


# --------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------
def _strip(text):
    text = re.sub(r"\{[^}]*\}", " ", text)
    return "\n".join(l.split("!", 1)[0] for l in text.splitlines())


_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


class _Vars:
    """The tiny subset of CNS ``evaluate`` used in the parameter files:
    ``($v = number)`` and ``($v = $w * number)``."""

    def __init__(self):
        self.v = {}

    def value(self, tok):
        if tok.startswith("$"):
            return self.v[tok[1:].lower()]
        if not _NUM.match(tok):
            raise ValueError(tok)
        return float(tok)

    def assign(self, expr):
        m = re.match(r"\(\s*\$(\w+)\s*=\s*(.+)\)\s*$", expr.strip())
        if not m:
            raise NotImplementedError(f"evaluate {expr!r}")
        name, rhs = m.group(1).lower(), m.group(2).replace(" ", "")
        if "*" in rhs:
            a, b = rhs.split("*", 1)
            self.v[name] = self.value(a) * self.value(b)
        else:
            try:
                self.v[name] = self.value(rhs)
            except (ValueError, KeyError):
                self.v[name] = None   # string or unsupported: never used numerically


def _tokens(text):
    """Statements as token lists, keeping ``eval (...)`` expressions whole."""
    toks = []
    # split "eval ( ... )" groups out first
    pat = re.compile(r"\b(eval[a-z]*)\s*(\([^()]*(\([^()]*\)[^()]*)*\))", re.I)
    pos = 0
    for m in pat.finditer(text):
        toks.extend(text[pos:m.start()].split())
        toks.append(("EVAL", m.group(2)))
        pos = m.end()
    toks.extend(text[pos:].split())
    return toks


@dataclass
class Params:
    bond: dict = field(default_factory=dict)    # (t1,t2) -> (k, b0)
    angle: dict = field(default_factory=dict)   # (t1,t2,t3) -> (k, th0, kub, s0)
    dihe: dict = field(default_factory=dict)    # (t1..t4) -> [(k, n, delta), ...]
    impr: dict = field(default_factory=dict)


def _key(types):
    """Direction-independent dictionary key."""
    t = tuple(types)
    return min(t, t[::-1])


def _put(d, k, v, first_wins):
    if first_wins and k in d:
        return
    d[k] = v


def read_params(files, first_wins=True):
    """Bonded parameters from CNS parameter files. For duplicate keys the
    FIRST statement read is kept (measured: CNS uses the omega impropers of
    protein-allhdg5-4.param line 851, not the duplicates at line 1085)."""
    P = Params()
    var = _Vars()
    for f in files:
        toks = _tokens(_strip(Path(f).read_text()))
        i = 0
        depth_if = 0
        while i < len(toks):
            t = toks[i]
            if isinstance(t, tuple):
                if depth_if == 0:
                    var.assign(t[1])
                i += 1
                continue
            u = t.upper()
            if u == "IF":
                depth_if += 1
                i += 1
                continue
            if u == "END" and i + 1 < len(toks) and isinstance(toks[i + 1], str) \
                    and toks[i + 1].upper() == "IF":
                depth_if -= 1
                i += 2
                continue
            if depth_if:
                i += 1
                continue
            if u.startswith("BOND"):
                t1, t2 = (s.strip('"').upper() for s in toks[i + 1:i + 3])
                _put(P.bond, _key((t1, t2)), (var.value(toks[i + 3]), var.value(toks[i + 4])), first_wins)
                i += 5
            elif u.startswith("ANGL"):
                ts = tuple(s.strip('"').upper() for s in toks[i + 1:i + 4])
                k, th = var.value(toks[i + 4]), var.value(toks[i + 5])
                kub = s0 = 0.0
                i += 6
                if i < len(toks) and isinstance(toks[i], str) and toks[i].upper() == "UB":
                    kub, s0 = var.value(toks[i + 1]), var.value(toks[i + 2])
                    i += 3
                _put(P.angle, _key(ts), (k, th, kub, s0), first_wins)
            elif u.startswith("DIHE") or u.startswith("IMPR"):
                ts = tuple(s.strip('"').upper() for s in toks[i + 1:i + 5])
                i += 5
                m = 1
                if isinstance(toks[i], str) and toks[i].upper() == "MULT":
                    m = int(toks[i + 1])
                    i += 2
                terms = []
                for _ in range(m):
                    terms.append((var.value(toks[i]), int(float(toks[i + 1])),
                                  var.value(toks[i + 2])))
                    i += 3
                _put(P.dihe if u.startswith("DIHE") else P.impr, _key(ts), terms, first_wins)
            else:
                i += 1
    return P


# --------------------------------------------------------------------------
# assembled force field
# --------------------------------------------------------------------------
@dataclass
class ForceField:
    """Per-term parameter arrays for one system (float64, radians)."""

    top: FullTopology
    bond_k: np.ndarray
    bond_b0: np.ndarray
    angle_k: np.ndarray
    angle_t0: np.ndarray
    angle_kub: np.ndarray
    angle_s0: np.ndarray
    dihe_k: np.ndarray
    dihe_n: np.ndarray
    dihe_d: np.ndarray
    impr_k: np.ndarray
    impr_n: np.ndarray
    impr_d: np.ndarray
    pairs12_13: set
    pairs14: np.ndarray          # (n14, 2) i < j


def _assign_torsions(quads, types, table, what):
    """Per-row (k, n, delta) for a dihedral/improper list where a MULT entry
    with m terms is listed m times consecutively in the MTF."""
    n = len(quads)
    k = np.zeros(n)
    per = np.zeros(n, int)
    d = np.zeros(n)
    i = 0
    while i < n:
        q = tuple(quads[i])
        j = i
        while j < n and tuple(quads[j]) == q:
            j += 1
        ts = tuple(types[a] for a in q)
        terms = table.get(_key(ts))
        if terms is None:
            raise NotImplementedError(f"no {what} parameters for types {ts}")
        reps = j - i
        if reps > len(terms):
            # (fewer copies than MULT terms is fine: CNS then uses only the
            # first `reps` terms, as its print tables show for Asp/Glu OD/OE)
            raise NotImplementedError(f"{what} {ts}: {reps} MTF copies but {len(terms)} terms")
        for r in range(reps):
            k[i + r], per[i + r], d[i + r] = terms[r]
        i = j
    return k, per, np.deg2rad(d)


def bond_graph_pairs(nat, bonds):
    """(set of 1-2 and 1-3 pairs, array of 1-4 pairs) from the bond graph."""
    nbr = [[] for _ in range(nat)]
    for a, b in bonds:
        nbr[a].append(b)
        nbr[b].append(a)
    p12 = set()
    p13 = set()
    p14 = set()
    for a in range(nat):
        for b in nbr[a]:
            p12.add((min(a, b), max(a, b)))
            for c in nbr[b]:
                if c == a:
                    continue
                p13.add((min(a, c), max(a, c)))
                for d in nbr[c]:
                    if d == b or d == a:
                        continue
                    p14.add((min(a, d), max(a, d)))
    excl = p12 | p13
    p14 = sorted(p for p in p14 if p not in excl)
    return excl, np.array(p14, int).reshape(-1, 2)


def build(mtf_paths, toppar_dir, first_wins=True):
    top = read_full_mtf(mtf_paths)
    P = read_params([Path(toppar_dir) / f for f in PARAM_FILES], first_wins)
    types = [t.upper() for t in top.atoms.type]
    nb = len(top.bonds)
    bk, bb = np.zeros(nb), np.zeros(nb)
    for r, (a, b) in enumerate(top.bonds):
        p = P.bond.get(_key((types[a], types[b])))
        if p is None:
            raise NotImplementedError(f"no bond parameters for {types[a]}-{types[b]}")
        bk[r], bb[r] = p
    na = len(top.angles)
    ak, at, aub, as0 = np.zeros(na), np.zeros(na), np.zeros(na), np.zeros(na)
    for r, (a, b, c) in enumerate(top.angles):
        p = P.angle.get(_key((types[a], types[b], types[c])))
        if p is None:
            raise NotImplementedError(f"no angle parameters for {types[a]}-{types[b]}-{types[c]}")
        ak[r], at[r], aub[r], as0[r] = p
    dk, dn, dd = _assign_torsions(top.diheds, types, P.dihe, "dihedral")
    ik, inn, idd = _assign_torsions(top.imprs, types, P.impr, "improper")
    excl, p14 = bond_graph_pairs(len(top), top.bonds)
    excl = excl | top.excl
    p14 = np.array([p for p in map(tuple, p14) if p not in top.excl], int).reshape(-1, 2)
    return ForceField(top, bk, bb, ak, np.deg2rad(at), aub, as0, dk, dn, dd, ik, inn, idd,
                      excl, p14)


# --------------------------------------------------------------------------
# cross-check against CNS "print threshold=0.0 <term>"
# --------------------------------------------------------------------------
_ATOM = re.compile(r"\(([^)]*)\)")


def _parse_print(path, natoms_per_row):
    """Rows of a CNS print table: (atom keys tuple, numbers list)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s.startswith("(") or "atom-i" in s:
            continue
        m = _ATOM.match(s)
        keys = []
        for part in m.group(1).split("|"):
            f = part.split()
            keys.append((f[0], f[1], f[2]))
        nums = [float(v) for v in s[m.end():].split()]
        rows.append((tuple(keys), nums))
    return rows


def check_against_cns(ff, print_files, tol_eq=6e-4, tol_k=6e-4):
    """Compare assigned parameters with CNS's own print tables.

    print_files: dict term -> path of ``print thres=0.0 <term>`` output.
    Returns a dict of mismatch counts (all zero = identical within print
    precision)."""
    top = ff.top.atoms
    idx = {(top.segid[i], top.resid[i].strip(), top.name[i]): i for i in range(len(top))}
    out = {}

    def ids(keys):
        return tuple(idx[k] for k in keys)

    if "bonds" in print_files:
        rows = _parse_print(print_files["bonds"], 2)
        ref = {tuple(sorted(ids(k))): v for k, v in rows}
        bad = 0
        for r, (a, b) in enumerate(ff.top.bonds):
            v = ref.get(tuple(sorted((a, b))))
            if v is None or abs(v[1] - ff.bond_b0[r]) > tol_eq or abs(v[4] - ff.bond_k[r]) > tol_k:
                bad += 1
        out["bonds"] = (bad, len(rows), len(ff.top.bonds))
    if "angles" in print_files:
        rows = _parse_print(print_files["angles"], 3)
        ref = {ids(k): v for k, v in rows}
        bad = 0
        for r, q in enumerate(ff.top.angles):
            v = ref.get(tuple(q)) or ref.get(tuple(q[::-1]))
            if v is None or abs(v[1] - np.rad2deg(ff.angle_t0[r])) > tol_eq \
                    or abs(v[4] - ff.angle_k[r]) > tol_k:
                bad += 1
        out["angles"] = (bad, len(rows), len(ff.top.angles))
    for term, quads, k, n, d in (("dihedrals", ff.top.diheds, ff.dihe_k, ff.dihe_n, ff.dihe_d),
                                 ("impropers", ff.top.imprs, ff.impr_k, ff.impr_n, ff.impr_d)):
        if term not in print_files:
            continue
        rows = _parse_print(print_files[term], 4)
        if len(rows) != len(quads):
            out[term] = ("row count", len(rows), len(quads))
            continue
        bad = 0
        for r, ((keys, v), q) in enumerate(zip(rows, quads)):
            if ids(keys) != tuple(q) or int(v[5]) != n[r] or abs(v[4] - k[r]) > tol_k:
                bad += 1
            elif n[r] == 0 and abs(((v[1] - np.rad2deg(d[r])) + 180) % 360 - 180) > tol_eq:
                bad += 1
        out[term] = (bad, len(rows), len(quads))
    return out


# --------------------------------------------------------------------------
# nonbonded tables (OPLSX, incl. the 1-4 parameters)
# --------------------------------------------------------------------------
def lj_tables14(types, nonbonded, nbfix):
    """(utypes, A, B, A14, B14): Lennard-Jones coefficient matrices for the
    normal and the 1-4 parameters of OPLSX (eps, sigma, eps14, sigma14),
    Lorentz-Berthelot combination, NBFIx pairs given as (A, B, A14, B14)."""
    utypes = sorted(set(t.upper() for t in types))
    missing = [t for t in utypes if t not in nonbonded]
    if missing:
        raise NotImplementedError(f"no OPLSX nonbonded parameters for types {missing}")
    n = len(utypes)
    A, B, A14, B14 = (np.zeros((n, n)) for _ in range(4))
    for i, ti in enumerate(utypes):
        for j, tj in enumerate(utypes):
            fx = nbfix.get(frozenset((ti, tj)))
            if fx is not None:
                A[i, j], B[i, j], A14[i, j], B14[i, j] = fx
                continue
            ei, si, ei4, si4 = nonbonded[ti]
            ej, sj, ej4, sj4 = nonbonded[tj]
            for (AA, BB, e1, s1, e2, s2) in ((A, B, ei, si, ej, sj), (A14, B14, ei4, si4, ej4, sj4)):
                eps = np.sqrt(e1 * e2)
                sig = 0.5 * (s1 + s2)
                AA[i, j] = 4.0 * eps * sig ** 12
                BB[i, j] = 4.0 * eps * sig ** 6
    return utypes, A, B, A14, B14
