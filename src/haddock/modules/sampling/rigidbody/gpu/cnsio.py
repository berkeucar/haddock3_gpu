"""Read CNS inputs (MTF/PSF topology, OPLSX nonbonded parameters, AIR tables).

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This file encodes
force-field parameter handling and restraint (AIR) parsing; see AI-POLICY.md.

Only what the GPU rigid-body protocol needs is supported:

* topology: CNS ``data_cns_mtf`` files written by ``topoaa`` (one per molecule),
* nonbonded parameters: the ``OPLSX`` block of ``protein-allhdg5-4.param``
  (``NONBonded`` lines, Lorentz-Berthelot combination, ``NBFIx`` overrides),
  which is what ``rigidbody.cns`` selects with ``$toppar.par_nonbonded``,
* restraints: CNS ``assign`` statements with the selection keywords ``segid``,
  ``resid``/``resi``, ``name``, ``resname``/``resn``, ``and``/``or``/``not`` and
  parentheses, and the three distance values ``d dminus dplus``.

Anything else raises ``NotImplementedError`` so that the caller can fall back
to CNS instead of silently computing a different energy.
"""
import re
import shlex
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np


@dataclass
class Topology:
    """Atoms of one or more molecules, in PSF order."""

    segid: list = field(default_factory=list)
    resid: list = field(default_factory=list)   # strings, as in the PSF
    resname: list = field(default_factory=list)
    name: list = field(default_factory=list)
    type: list = field(default_factory=list)
    charge: list = field(default_factory=list)
    mass: list = field(default_factory=list)

    def __len__(self):
        return len(self.name)

    def extend(self, other):
        for k in ("segid", "resid", "resname", "name", "type", "charge", "mass"):
            getattr(self, k).extend(getattr(other, k))

    def key(self, i):
        return (self.segid[i], self.resid[i].strip(), self.name[i])


def read_mtf(path):
    """Read a CNS ``data_cns_mtf`` topology (atoms only)."""
    top = Topology()
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines) and not lines[i].startswith("_cns_mtf_atom.atom_mass"):
        i += 1
    if i == len(lines):
        if any(l.strip().startswith("PSF") for l in lines[:3]):
            raise NotImplementedError(f"{path}: X-PLOR PSF format not supported")
        raise ValueError(f"{path}: no _cns_mtf_atom loop found")
    i += 1
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith(("#", "loop_", "_")):
            break
        f = shlex.split(s)
        if len(f) < 8 or f[0] == "-1":   # "-1 ' ' ..." closes the loop
            break
        top.segid.append(f[1].strip())
        top.resid.append(f[2].strip())
        top.resname.append(f[3].strip())
        top.name.append(f[4].strip())
        top.type.append(f[5].strip())
        top.charge.append(float(f[6]))
        top.mass.append(float(f[7]))
        i += 1
    return top


def read_pdb_coords(path, top):
    """Coordinates for the atoms of ``top`` from a PDB, matched on
    (segid, resid, name) as CNS ``coor`` does. Returns (N, 3) float64."""
    index = {top.key(i): i for i in range(len(top))}
    xyz = np.full((len(top), 3), np.nan)
    opener = open
    if str(path).endswith(".gz"):
        import gzip

        def opener(p):
            return gzip.open(p, "rt")
    with opener(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            seg = line[72:76].strip() or line[21].strip()
            k = (seg, line[22:27].strip(), line[12:16].strip())
            if k in index:
                xyz[index[k]] = (float(line[30:38]), float(line[38:46]),
                                 float(line[46:54]))
    return xyz


# --------------------------------------------------------------------------
# OPLSX nonbonded parameters
# --------------------------------------------------------------------------
def _block(text, start_pat, end_pat):
    m = re.search(start_pat, text)
    if not m:
        raise ValueError(f"block {start_pat!r} not found")
    rest = text[m.end():]
    e = re.search(end_pat, rest)
    return rest[: e.start()] if e else rest


def _strip_comments(text):
    text = re.sub(r"\{[^}]*\}", " ", text)          # CNS { ... } comments
    return "\n".join(l.split("!", 1)[0] for l in text.splitlines())


def read_oplsx(param_file):
    """(nonbonded, nbfix) from the OPLSX block of protein-allhdg5-4.param.

    nonbonded: type -> (eps, sigma, eps14, sigma14)
    nbfix: frozenset({t1, t2}) -> (A, B, A14, B14)
    """
    text = Path(param_file).read_text()
    blk = _strip_comments(_block(text, r'elseif\s*\(\$par_nonbonded\s+eq\s+"OPLSX"\)\s*then',
                                 r"\n\s*elseif\s*\("))
    nb, fix = {}, {}
    for line in blk.splitlines():
        f = line.split()
        if not f:
            continue
        kw = f[0].upper()
        if kw.startswith("NONB") and len(f) >= 6:
            nb[f[1].upper()] = tuple(float(x) for x in f[2:6])
        elif kw.startswith("NBFI") and len(f) >= 7:
            fix[frozenset((f[1].upper(), f[2].upper()))] = tuple(float(x) for x in f[3:7])
    return nb, fix


def lj_tables(types, nonbonded, nbfix):
    """A, B coefficient matrices (E = A/r^12 - B/r^6) for the given type list.

    Lorentz-Berthelot: eps_ij = sqrt(eps_i eps_j), sigma_ij = (sigma_i+sigma_j)/2,
    A = 4 eps sigma^12, B = 4 eps sigma^6; NBFIx pairs give A and B directly."""
    utypes = sorted(set(t.upper() for t in types))
    missing = [t for t in utypes if t not in nonbonded]
    if missing:
        raise NotImplementedError(f"no OPLSX nonbonded parameters for types {missing}")
    n = len(utypes)
    A = np.zeros((n, n))
    B = np.zeros((n, n))
    for i, ti in enumerate(utypes):
        for j, tj in enumerate(utypes):
            fx = nbfix.get(frozenset((ti, tj)))
            if fx is not None:
                A[i, j], B[i, j] = fx[0], fx[1]
                continue
            ei, si = nonbonded[ti][:2]
            ej, sj = nonbonded[tj][:2]
            eps = np.sqrt(ei * ej)
            sig = 0.5 * (si + sj)
            A[i, j] = 4.0 * eps * sig ** 12
            B[i, j] = 4.0 * eps * sig ** 6
    return utypes, A, B


# --------------------------------------------------------------------------
# CNS atom selections and AIR tables
# --------------------------------------------------------------------------
_TOKEN = re.compile(r"\(|\)|[^\s()]+")


class _SelParser:
    """Recursive-descent parser for the CNS selection subset used in AIRs.

    Grammar: expr := term ('or' term)* ; term := factor ('and' factor)* ;
    factor := 'not' factor | '(' expr ')' | keyword value
    """

    def __init__(self, tokens, top):
        self.t = tokens
        self.p = 0
        self.top = top
        self.n = len(top)

    def peek(self):
        return self.t[self.p].lower() if self.p < len(self.t) else None

    def take(self):
        tok = self.t[self.p]
        self.p += 1
        return tok

    def expr(self):
        m = self.term()
        while self.peek() == "or":
            self.take()
            m = m | self.term()
        return m

    def term(self):
        m = self.factor()
        while self.peek() == "and":
            self.take()
            m = m & self.factor()
        return m

    def factor(self):
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of selection")
        if tok == "not":
            self.take()
            return ~self.factor()
        if tok == "(":
            self.take()
            m = self.expr()
            if self.take() != ")":
                raise ValueError("missing ')' in selection")
            return m
        if tok.startswith("segi"):
            key = "segid"
        elif tok in ("resid", "resi"):
            key = "resid"
        elif tok in ("resname", "resn"):
            key = "resname"
        elif tok == "name":
            key = "name"
        elif tok == "all":
            self.take()
            return np.ones(self.n, bool)
        else:
            raise NotImplementedError(f"selection keyword {tok!r} not supported")
        self.take()
        val = self.take()
        return self.match(key, val)

    def match(self, key, val):
        vals = getattr(self.top, key)
        if key == "resid" and ":" in val:
            lo, hi = (int(x) for x in val.split(":"))
            return np.array([lo <= int(re.sub(r"\D+$", "", v) or 0) <= hi for v in vals])
        pat = val.upper().replace("#", "*").replace("%", "?")
        if any(c in pat for c in "*?"):
            return np.array([fnmatchcase(v.upper(), pat) for v in vals])
        return np.array([v.upper() == pat for v in vals])


def parse_selection(text, top):
    toks = _TOKEN.findall(text)
    p = _SelParser(toks, top)
    m = p.expr()
    if p.p != len(toks):
        raise ValueError(f"trailing tokens in selection: {toks[p.p:]}")
    return m


@dataclass
class Restraint:
    sel1: np.ndarray   # atom indices
    sel2: np.ndarray
    d: float
    dminus: float
    dplus: float


def _split_assign(body):
    """Split the text after 'assign' into two parenthesised selections and
    the numbers that follow."""
    out, depth, start, i = [], 0, None, 0
    while i < len(body) and len(out) < 2:
        c = body[i]
        if c == "(":
            if depth == 0:
                start = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                out.append(body[start + 1:i])
        i += 1
    return out, body[i:]


def read_tbl(path, top):
    """AIRs from a CNS restraint table. Each restraint is
    ``assign (sel1) (sel2) d dminus dplus``; ``or`` sub-assignments are not
    supported."""
    text = _strip_comments(Path(path).read_text())
    chunks = re.split(r"\bassi[a-z]*\b", text, flags=re.I)[1:]
    res = []
    for ch in chunks:
        sels, rest = _split_assign(ch)
        if len(sels) != 2:
            raise ValueError(f"cannot parse assign statement: {ch[:80]!r}")
        nums = rest.split()
        if len(nums) < 3:
            raise ValueError(f"assign without d dminus dplus: {ch[:80]!r}")
        if len(nums) > 3:
            raise NotImplementedError("extra tokens after an assign statement "
                                      f"(e.g. 'or' sub-assignments): {nums[3:6]}")
        i1 = np.nonzero(parse_selection(sels[0], top))[0]
        i2 = np.nonzero(parse_selection(sels[1], top))[0]
        res.append(Restraint(i1, i2, float(nums[0]), float(nums[1]), float(nums[2])))
    return res
