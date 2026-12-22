"""Torsion-angle topology (rigid groups, joints, trees) as CNS builds it for
``dynamics torsion`` in flexref's ``torsiontop.cns``.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This decides which
degrees of freedom the torsion-angle MD has (AI-POLICY.md: docking algorithm).
The rules below were inferred from CNS's own topology reports (``DTOREST2:
total number of groups / joints``, ``TORMD3: number of degrees of freedom``)
on probe systems; ``count_check`` compares them.

Rules:
1. ``fix group`` statements of torsiontop.cns, applied in order; an atom
   selected by a later statement leaves the group it was in (overwrite);
2. atoms of one fix group form one rigid body per bond-connected piece (a
   group whose atoms are not all bonded together is split into its pieces;
   in cool3 this cuts the receptor core at every flexible backbone segment);
3. every other bond (i, j) is a joint, unless
   - one side is a single terminal atom (rotation would move nothing), or
   - a dihedral OR improper term whose two central atoms are (i, j) has a
     force constant > kdihmax (CNS ``kdihmax = 23``): such bonds are rigid
     (this is what keeps peptide bonds planar outside the explicit groups);
4. groups = connected components of the atom graph after deleting joint bonds;
5. a joint that would close a loop is cut (the bond stays an energy term).
6. number the final groups in CNS surviving-label order before rooting.
7. choose each base across the entire remaining forest in that numbering.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from operator import index

import numpy as np


def _match(name, pat):
    return fnmatchcase(name.upper(), pat.upper().replace("%", "?").replace("#", "*"))


class Sel:
    """Atom selections over a FullTopology for the torsiontop statements."""

    def __init__(self, top):
        a = top.atoms
        self.n = len(a)
        self.name = [s.upper() for s in a.name]
        self.resn = [s.upper() for s in a.resname]
        self.resid = [s.strip() for s in a.resid]
        self.seg = list(a.segid)
        self.res_of = [(self.seg[i], self.resid[i]) for i in range(self.n)]
        self.byres = defaultdict(list)
        for i, k in enumerate(self.res_of):
            self.byres[k].append(i)

    def names(self, *pats):
        if not hasattr(self, "_names_cache"):
            self._names_cache = {}
        if pats not in self._names_cache:
            self._names_cache[pats] = np.array(
                [any(_match(n, p) for p in pats) for n in self.name])
        return self._names_cache[pats].copy()

    def resns(self, *res):
        r = set(x.upper() for x in res)
        return np.array([x in r for x in self.resn])

    def residue_of(self, i):
        m = np.zeros(self.n, bool)
        m[self.byres[self.res_of[i]]] = True
        return m


_STATIC_CACHE = {}


def torsiontop_groups(top, store5, segids, ncomp=2):
    """Group label per atom (-1 = no fix group) from torsiontop.cns, for an
    all-atom protein system. store5: per-atom flexibility flag (> 0 flexible).

    Every ``fix group`` statement except the last loop (the non-flexible part
    of each segment, which depends on store5, i.e. on the coordinates) depends
    on the topology only; its labels are computed once per topology and cached
    (``_torsiontop_static``), then the store5-dependent statements are applied
    in the same order with the same label counter -- identical result."""
    key = id(top)
    if key not in _STATIC_CACHE or _STATIC_CACHE[key][0] is not top:
        lab0, g0, segmask = _torsiontop_static(top)
        _STATIC_CACHE[key] = (top, lab0, g0, segmask)
    _, lab0, g0, segmask = _STATIC_CACHE[key]
    lab = lab0.copy()
    g = g0
    st = np.asarray(store5)
    for sid in segids[:ncomp]:
        mask = segmask[sid] & ~(st > 0)
        if mask.any():
            lab[mask] = g
            g += 1
    return lab


def _torsiontop_static(top):
    """The topology-only ``fix group`` statements of torsiontop.cns, in order.
    Returns (labels, next label, {segid: mask})."""
    s = Sel(top)
    lab = np.full(s.n, -1)
    g = [0]

    def fix(mask):
        if mask.any():
            lab[mask] = g[0]
            g[0] += 1

    ca = [i for i in range(s.n) if s.name[i] == "CA"]
    prev = 0
    last = 0
    for i in ca:   # "for $atom_id in id (name CA)": ALL CA atoms, in id order
        if prev > 0 or (prev == 0 and False):
            pass
        if prev:
            fix((s.residue_of(prev - 1) & s.names("C", "O")) |
                (s.residue_of(i) & s.names("N", "HN")))
        prev = i + 1          # CNS ids are 1-based; 0 means "none yet"
        last = i + 1
    if last:
        fix(s.residue_of(last - 1) & s.names("C", "OT1", "OT2", "OXT"))
    if s.names("BB").any():
        raise NotImplementedError("coarse-grained models")
    for i in ca:
        if s.resn[i] in ("PHE", "TRP", "HIS", "ASP", "ASN", "NEP"):
            fix(s.residue_of(i) & s.names("CG", "%D*", "%Z*", "%E*", "%H*", "SC#"))
    for i in ca:
        if s.resn[i] == "TYR":
            fix(s.residue_of(i) & s.names("CG", "%D*", "%Z*", "%E*", "OH", "SC#"))
    for i in ca:
        if s.resn[i] in ("GLN", "GLU"):
            fix(s.residue_of(i) & s.names("%D*", "%E*"))
    for i in ca:
        if s.resn[i] == "ARG":
            fix(s.residue_of(i) & s.names("%E*", "%Z*", "%H*", "SC#"))
    fix(s.resns("PRO") & ~s.names("C", "O"))
    unsupported = ("GCP", "HEC", "CYM", "WAT", "HOH", "ANI", "DAN", "XAN", "SHA")
    if s.resns(*unsupported).any() or any(n.startswith("TIP") for n in s.resn):
        raise NotImplementedError("sugars/hemes/CYM/waters/shape not supported")
    if any(n == "C1'" for n in s.name):
        raise NotImplementedError("nucleic acids not supported")
    segmask = {sid: np.array([x == sid for x in s.seg]) for sid in set(s.seg)}
    return lab, g[0], segmask


@dataclass
class Tree:
    """Torsion tree(s) over rigid groups.

    group[i]       zero-based CNS group index of atom i
    parent[g]      parent group (-1 for a base)
    j_in[g]        atom of the PARENT group on the joint bond (axis start)
    j_out[g]       atom of group g on the joint bond (axis end)
    order          groups in breadth-first order (parents before children)
    bases          roots in selection order (CNS order by default)
    cut            joint bonds removed to open closed loops
    """
    group: np.ndarray
    parent: np.ndarray
    j_in: np.ndarray
    j_out: np.ndarray
    order: np.ndarray
    bases: list
    cut: list = field(default_factory=list)

    @property
    def ngroups(self):
        return len(self.parent)

    @property
    def njoints(self):
        return int((self.parent >= 0).sum())

    @property
    def ndof(self):
        return self.njoints + 6 * len(self.bases)

    def depth(self):
        d = np.zeros(self.ngroups, int)
        for g in self.order:
            if self.parent[g] >= 0:
                d[g] = d[self.parent[g]] + 1
        return d


def _number_groups(partition, neighbors, cutset):
    """Return zero-based CNS IDs for the final rigid components.

    Atoms are visited by index, higher neighbors in MTF record order.
    When two provisional labels meet, the higher neighbor keeps its label.
    A directed union implements CNS's global replacement, including when
    several merges happen at one atom. See VELOCITY_REFERENCE.md.
    """
    labels = [-1] * len(partition)
    parent = []

    def survivor(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for i, adjacent in enumerate(neighbors):
        if labels[i] < 0:
            labels[i] = len(parent)
            parent.append(labels[i])
        for j in adjacent:
            if j <= i or partition[i] != partition[j] or (i, j) in cutset:
                continue
            if labels[j] < 0:
                labels[j] = labels[i]
            else:
                parent[survivor(labels[i])] = survivor(labels[j])

    live = [k for k, p in enumerate(parent) if k == p]
    if len(live) != len(set(partition)):
        raise ValueError("disconnected rigid group after loop cuts")
    compact = {label: g for g, label in enumerate(live)}
    return np.array([compact[survivor(label)] for label in labels], dtype=int)


def _cns_base(remaining, size, degree):
    """Choose one root across all remaining trees in CNS group order.

    The last eligible group seeds the scan. Replacement requires both
    size and degree to be at least as large, so a later exact tie wins.
    See the CPU graph controls in VELOCITY_REFERENCE.md.
    """
    base = next((g for g in reversed(remaining) if degree[g] and size[g] >= 3), None)
    if base is None:
        base = next((g for g in reversed(remaining) if not degree[g]), None)
    if base is None:
        base = next((g for g in reversed(remaining) if size[g] >= 2), None)
    if base is None:
        raise ValueError("no suitable CNS base")
    for g in remaining:
        if size[g] >= size[base] and degree[g] >= degree[base]:
            base = g
    return base


def _ordered_bases(size, adj, base_pref):
    """Remove the winning component after each selection, preserving ID order."""
    remaining = list(range(len(size)))
    degree = [len(adj[g]) for g in remaining]
    if any(not degree[g] and size[g] == 1 for g in remaining):
        raise ValueError("isolated singleton outside the CNS reference cases")
    bases = []
    while remaining:
        # Explicit callbacks keep the historical per-component interface.
        start = (_cns_base(remaining, size, degree) if base_pref is None
                 else remaining[0])
        component = []
        seen = {start}
        queue = deque([start])
        while queue:
            g = queue.popleft()
            component.append(g)
            for h, _, _ in adj[g]:
                if h not in seen:
                    seen.add(h)
                    queue.append(h)
        if sum(degree[g] for g in component) != 2 * (len(component) - 1):
            raise ValueError("expected a forest after loop cuts")
        base = start if base_pref is None else index(base_pref(component))
        if base not in seen:
            raise ValueError("base outside its component")
        bases.append(base)
        remaining = [g for g in remaining if g not in seen]
    return bases


def build_tree(ff, fixlab, kdihmax=23.0, base_pref=None):
    """Construct torsion trees with CNS numbering and ordered base selection.

    An explicit base_pref picks one root per component in minimum-ID
    component order for diagnostic comparisons.
    """
    top = ff.top
    n = len(top)
    if not n:
        raise ValueError("empty torsion topology")
    # Keep both endpoint lists in input order for CNS group numbering.
    nbr = [[] for _ in range(n)]
    for a, b in top.bonds:
        a, b = index(a), index(b)
        if not (0 <= a < n and 0 <= b < n) or a == b or b in nbr[a]:
            raise ValueError("invalid or duplicate bond")
        nbr[a].append(b)
        nbr[b].append(a)
    stiff = set()
    for quads, ks in ((top.diheds, ff.dihe_k), (top.imprs, ff.impr_k)):
        for q, k in zip(quads, ks):
            if k > kdihmax:
                stiff.add((min(q[1], q[2]), max(q[1], q[2])))
    # union-find over atoms
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra

    # a fix group is rigid only within each of its bond-connected pieces:
    # CNS splits a group whose atoms are not connected (measured: in cool3
    # the receptor core is cut into pieces at every flexible backbone
    # segment, which then move independently; there are no closed loops)
    for a, b in top.bonds:
        if fixlab[a] >= 0 and fixlab[a] == fixlab[b]:
            union(int(a), int(b))
    # prolines (AI-written, not yet reviewed by a human): measured against
    # CNS tree dumps (LoGi1/sltY dev model 13, no-MD probes with modified
    # torsiontop.cns): the ring N, CA, CB, CG, CD always stays one rigid piece
    # (an interface Pro whose backbone is in the core keeps its whole ring in
    # the core) and the Pro CA-C bond is never a joint (the next peptide plane
    # rides with the ring), whether the Pro fix group is one statement for all
    # prolines, one per residue, or excludes N; without any Pro fix group CNS
    # does make CA-C a joint. Mechanism inside CNS not identified; this
    # reproduces its trees.
    res_atoms = defaultdict(dict)
    A = top.atoms
    for i in range(n):
        if str(A.resname[i]).strip() == "PRO":
            res_atoms[(str(A.segid[i]).strip(), str(A.resid[i]).strip())][str(A.name[i]).strip()] = i
    for at in res_atoms.values():
        ring = [at[k] for k in ("N", "CA", "CB", "CG", "CD") if k in at]
        for x in ring[1:]:
            union(ring[0], x)
        if "CA" in at and "C" in at:
            union(at["CA"], at["C"])
    joints = []
    for a, b in top.bonds:
        a, b = int(a), int(b)
        key = (min(a, b), max(a, b))
        if find(a) == find(b):
            continue
        if fixlab[a] >= 0 and fixlab[a] == fixlab[b]:
            continue
        if key in stiff:
            union(a, b)
            continue
        joints.append(key)
    # closed loops (disulfide bridges; AI-written, not yet reviewed by a
    # human): CNS's torsion topology reports 'Loop detected: bond "A-106-CYS-SG"
    # and "A-139-CYS-SG" unfixed' and leaves that bond out of the tree, the
    # bond's energy terms holding the loop closed (measured on the LoGi1/sltY
    # dev model 13: its side/back trees have the CA-CB joint of Cys139 and no
    # CB-SG joint, i.e. SG became terminal and joined CB's group). Joints are
    # added to a forest over the rigid pieces, SG-SG bonds last; a joint that
    # would close a cycle is cut, so the disulfide bond is the one cut whenever
    # it lies on the loop.
    lpar = {}

    def lfind(x):
        x = find(x)
        lpar.setdefault(x, x)
        while lpar[x] != x:
            lpar[x] = lpar[lpar[x]]
            x = lpar[x]
        return x

    names = [str(top.atoms.name[i]).strip() for i in range(n)]

    def is_ss(e):
        return names[e[0]] == "SG" and names[e[1]] == "SG"

    loop_cut = []
    keep = set()
    for e in sorted(joints, key=is_ss):            # stable: SG-SG bonds last
        ra, rb = lfind(e[0]), lfind(e[1])
        if ra == rb:
            loop_cut.append(e)
        else:
            lpar[rb] = ra
            keep.add(e)
    joints = [e for e in joints if e in keep]
    cutset = set(loop_cut)
    # bonds that remain in the tree topology (a cut bond is not a tree bond)
    deg = [sum(1 for y in nbr[x] if (min(x, y), max(x, y)) not in cutset) for x in range(n)]
    # terminal atoms: a joint whose one side is a single atom with no other
    # (tree) bond moves nothing -> merge (iterate, merging can create new
    # terminals)
    changed = True
    while changed:
        changed = False
        comp_size = defaultdict(int)
        for i in range(n):
            comp_size[find(i)] += 1
        keep = []
        for a, b in joints:
            if find(a) == find(b):
                changed = True
                continue
            term = False
            for x, y in ((a, b), (b, a)):
                if comp_size[find(y)] == 1 and deg[y] == 1:
                    term = True
            if term:
                union(a, b)
                changed = True
            else:
                keep.append((a, b))
        joints = keep
    # Label the final partition once. All joint and base indices below
    # use these IDs, including the IDs exposed to a base_pref callback.
    group = _number_groups([find(i) for i in range(n)], nbr, cutset)
    size = np.bincount(group)
    G = len(size)
    adj = defaultdict(list)
    for a, b in joints:
        adj[group[a]].append((group[b], a, b))
        adj[group[b]].append((group[a], b, a))
    parent = np.full(G, -2)
    j_in = np.full(G, -1)
    j_out = np.full(G, -1)
    order = []
    bases = _ordered_bases(size, adj, base_pref)
    for base in bases:
        parent[base] = -1
        dq = deque([base])
        order.append(base)
        while dq:
            g = dq.popleft()
            for h, a, b in sorted(adj[g], key=lambda t: (t[1], t[2])):
                if h == parent[g]:
                    continue
                parent[h] = g
                j_in[h], j_out[h] = a, b
                order.append(h)
                dq.append(h)
    return Tree(group, parent, j_in, j_out, np.array(order), bases, loop_cut)


# --------------------------------------------------------------------------
# flexible segments (flex_segment*.cns, flexauto-neighbors.cns)
# --------------------------------------------------------------------------
def flexauto(sel, x, segids, flcut=5.0):
    """store5-like mask (bool per atom) of flexauto-neighbors.cns for each
    segment, from coordinates x (N, 3):

    * residues of segment S with an atom within flcut of an atom of another
      segment (``byres (segid S and (not segid S) around 5.0)``),
    * then each such residue r flags residues r-1 and r (sic: the script sets
      $nexres = $inres, so r+1 is NOT added; the r-1 / r pair is what CNS
      does), and only those flagged residues stay flexible.
    Returns {segid: bool mask}."""
    from scipy.spatial import cKDTree

    seg = _segs(sel)
    out = {}
    for s in segids:
        ins = seg == s
        other = ~ins
        t = cKDTree(x[other])
        d, _ = t.query(x[ins], k=1, distance_upper_bound=flcut + 1e-9)
        near = np.zeros(sel.n, bool)
        near[np.nonzero(ins)[0][d <= flcut]] = True
        rn = _resnums(sel)
        v = np.unique(rn[near])
        flag = np.union1d(v - 1, v)
        out[s] = ins & np.isin(rn, flag)
    return out


def _resnums(sel):
    """Residue numbers (int) of every atom, cached on the Sel."""
    if not hasattr(sel, "_rn"):
        sel._rn = np.array([_resnum(r) for r in sel.resid])
    return sel._rn


def _segs(sel):
    if not hasattr(sel, "_sg"):
        sel._sg = np.array(sel.seg)
    return sel._sg


def _resnum(r):
    import re
    m = re.match(r"-?\d+", r.strip())
    return int(m.group(0)) if m else 0


def store5(sel, x, segids, fle, mode):
    """store5 flags for flex_segment.cns ('fle'), flex_segment_side.cns
    ('side') and flex_segment_back.cns ('back'), with automatic segments
    (nseg = -1) for every molecule as in the campaign config.

    fle: list of (start, end, segid) fully flexible segments."""
    st = np.zeros(sel.n, int)
    if mode in ("side", "back"):
        auto = flexauto(sel, x, segids)
        for k, s in enumerate(segids, start=1):
            st[auto[s]] = k
            if mode == "side":
                # flex_segment_side.cns: after each molecule's automatic
                # definition, backbone atoms of ALL molecules lose the flag
                st[sel.names("CA", "BB", "C", "N", "O")] = 0
    rn = _resnums(sel)
    seg = _segs(sel)
    for a, b, s in fle:
        st[(seg == s) & (rn >= a) & (rn <= b)] = 1
    return st
