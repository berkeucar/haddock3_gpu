"""Backbone dihedral restraints of ``protein-ss-restraints-alpha-beta.cns``
(flexref ``ssdihed = alphabeta``), rebuilt for the GPU path.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Restraint logic
(AI-POLICY.md): which residues get phi/psi restraints and with which
equilibrium values. Reproduces the CNS script statement by statement,
including its quirks (checked against CNS's own restraint list, see
gpu_agent/runs/flexref/eval/scripts/cnstad/t_ssdihed.py):

* for every residue of every protein segment (one ``tag`` atom per residue,
  in atom order): phi = C(i-1)-N-CA-C, psi = N-CA-C-N(i+1), measured on the
  coordinates at the time the script runs (the flexref input structure);
* the existence tests ``show sum (store1) (resid $rprec and name C)`` are NOT
  restricted to the residue's segment; when the neighbour exists only in
  another segment the ``pick dihedral`` fails and CNS keeps ``$result`` from
  the preceding ``show sum``, i.e. the angle becomes the COUNT of matching
  atoms (e.g. 1.0);
* the alpha/beta tests reduce, because each ``max`` is immediately
  overwritten, to: alpha if phi <= -37 and psi <= -27; beta if phi <= -105
  and psi <= 145 (exact float equality after ``max``);
* a residue that passes either test gets BOTH restraints, C=1, equilibrium =
  the measured angle, range = error_dih, exponent 2. An ``assign`` whose atoms
  do not exist in the segment selects nothing and is dropped by CNS.
The overall ``scale`` (200 here) is replaced by every SA stage's
``restraints dihedral scale``; the initial EM runs at 200.
"""
import numpy as np

SS_SCALE = 200.0


def _dihedral_deg(p1, p2, p3, p4):
    b1, b2, b3 = p2 - p1, p3 - p2, p4 - p3
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    y = np.linalg.norm(b2) * np.dot(b1, n2)
    x = np.dot(n1, n2)
    return float(np.degrees(np.arctan2(y, x)))


def build(atoms, x, prot_segids, error_dih=10.0):
    """Return (quads (R,4) int, k (R,), phi0_deg (R,), err_deg (R,)).

    atoms: cnsio topology atoms (segid/resid/name/resname lists); x (N,3)
    coordinates of the flexref input structure; prot_segids: the
    ``$prot_segid_<n>`` segments in order."""
    seg = [s.strip() for s in atoms.segid]
    rid = [s.strip() for s in atoms.resid]
    nam = [s.strip().upper() for s in atoms.name]
    rsn = [s.strip().upper() for s in atoms.resname]
    idx = {(seg[i], rid[i], nam[i]): i for i in range(len(seg))}
    count_name = {}
    for i in range(len(seg)):
        count_name[(rid[i], nam[i])] = count_name.get((rid[i], nam[i]), 0) + 1

    quads, phi0 = [], []
    for sg in prot_segids:
        seen = []
        for i in range(len(seg)):
            if seg[i] != sg or rsn[i].startswith("TIP"):
                continue
            if not seen or seen[-1] != rid[i]:
                if rid[i] not in seen:
                    seen.append(rid[i])
        for r in seen:
            ri = int(float(r))
            rprec, rnext = str(ri - 1), str(ri + 1)
            phi = psi = None
            alpha = beta = 0
            qphi = (( sg, rprec, "C"), (sg, r, "N"), (sg, r, "CA"), (sg, r, "C"))
            qpsi = ((sg, r, "N"), (sg, r, "CA"), (sg, r, "C"), (sg, rnext, "N"))
            n_prev = count_name.get((rprec, "C"), 0)
            if n_prev != 0:
                if all(q in idx for q in qphi):
                    phi = _dihedral_deg(*(x[idx[q]] for q in qphi))
                else:
                    phi = float(n_prev)          # $result of the show sum
                alpha = 1 if max(phi, -37.0) == -37.0 else 0
                beta = 1 if max(phi, -105.0) == -105.0 else 0
            n_next = count_name.get((rnext, "N"), 0)
            if n_next != 0:
                if all(q in idx for q in qpsi):
                    psi = _dihedral_deg(*(x[idx[q]] for q in qpsi))
                else:
                    psi = float(n_next)
                if max(psi, -27.0) == -27.0:
                    alpha += 1
                if max(psi, 145.0) == 145.0:
                    beta += 1
            if alpha == 2 or beta == 2:
                for q, ang in ((qphi, phi), (qpsi, psi)):
                    if ang is not None and all(a in idx for a in q):
                        quads.append([idx[a] for a in q])
                        phi0.append(ang)
    R = len(quads)
    return (np.asarray(quads, int).reshape(R, 4), np.ones(R), np.asarray(phi0, float),
            np.full(R, float(error_dih)))
