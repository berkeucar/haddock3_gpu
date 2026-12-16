"""Cartesian energy minimisation (CNS ``minimize powell``) for flexref, on GPU.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This is the
docking-refinement energy minimiser and the molecular potential it descends
(AI-POLICY.md: energy terms, restraint logic, CNS parameter handling). Every
formula is the agent's reading of ``flexref.cns`` + ``setflags.cns`` as
configured for the campaign; the energy terms themselves are from
``energy.py`` (checked against the CNS binary, see TAD_NOTES.md item 2). A
human must review this file.

What ``flexref.cns`` does at an EM stage (lines 361-378 initial, 451-460 final):

* the active energy = bond + angle + dihe + impr + vdw + elec + noe(AIR) +
  cdih, i.e. the FULL force field (NOT the intermolecular-only scoring terms
  of parity.py). ``setflags.cns`` turns elec/dihed on per ``elecflag`` /
  ``dihedflag`` (both true for the campaign config).
* nonbonded interaction weights (CNS ``igroup``): intra-segment 1, inter-
  segment ``kinter``. At the INITIAL EM ``scale_inter`` has not run yet, so
  kinter = 1 (full). The driver passes the per-stage kinter for later EMs.
* restraint scales are the stage values (initial EM: ``*_hot``).
* only a subset of atoms moves. The fixed selection (both EMs) is
  ``(attr store5 = 0 or name OO or resn SHA) and not name H* and not water``;
  so the FREE atoms are: all hydrogens, all water, and the flexible-segment
  heavy atoms (store5 != 0) except ``OO`` and shape (``SHA``) beads.
* ``minimize powell nstep=N drop=10`` : Powell conjugate-gradient, N steps,
  ``drop`` = expected energy decrease used to size the first trial step.

The minimiser here is a Polak-Ribiere(+) nonlinear conjugate gradient with
Powell restarts and a backtracking (Armijo) line search -- the faithful
analogue of CNS ``powell``. Gate 3 is a PAIRED statistical comparison within
the stage0 noise, NOT a bit-for-bit match of CNS's search path (TAD_NOTES);
what matters is that EM descends the same potential to a comparable local
minimum. Monotone energy decrease and ``|grad| -> 0`` are verified in
``scripts/cnstad/t_em.py`` (no CNS run needed); a CNS ``minimize powell``
parity on a dev model is the cross-check to run once the baseline frees the
hpce705 cores.
"""
from dataclasses import dataclass

import numpy as np
import torch

from . import energy as E


WATER_RESN = ("WAT", "HOH", "TIP", "TIP3", "TIP4", "TIP5")


def free_atom_mask(top, store5):
    """Boolean (N,) of atoms the flexref EM lets move, from the CNS fix
    selection ``(store5=0 or name OO or resn SHA) and not H* and not water``.

    Free = hydrogens | water | (store5 != 0 and name != OO and resn != SHA).
    """
    name = np.array(top.name)
    resn = np.array([r.strip().upper() for r in top.resname])
    store5 = np.asarray(store5)
    isH = np.array([n.strip().upper().startswith("H") for n in name])
    iswat = np.isin(resn, [w.upper() for w in WATER_RESN]) | np.array(
        [r.startswith("TIP") for r in resn])
    heavy_flex = (store5 != 0) & (name != "OO") & (resn != "SHA")
    return isH | iswat | heavy_flex


@dataclass
class EMScales:
    """Energy weights/scales active during one EM stage."""

    kinter: float = 1.0          # inter-segment nonbonded weight (igroup)
    air_scale: float = 1.0       # AIR class scale (ambig/dist/hbond share here)
    air_rsw: float = 1.0
    air_asym: float = 2.0
    air_mrsw: float = 1.0
    air_masym: float = -0.1
    air_ceiling: float = 1000.0
    cdih_scale: float = 1.0


class MDPotential:
    """Differentiable flexref MD/EM potential for ONE system, batched over B
    models that share the topology (so one nonbonded pair list per model).

    Assembled from energy.py: ForceFieldTorch (bonded + weighted nonbonded),
    AIR (one class), CDIH. BSA/desolvation are scoring-only (``calc_free-ene``)
    and are NOT part of the force field, so they are excluded here -- CNS does
    not minimise against them.
    """

    def __init__(self, fft: E.ForceFieldTorch, air: E.AIR, cdih: E.CDIH,
                 device="cpu", dtype=torch.float64):
        self.fft = fft
        self.air = air
        self.cdih = cdih
        self.dev = torch.device(device)
        self.dt = dtype
        self.seg = np.asarray(fft.seg)

    def pairs_for(self, x):
        """Nonbonded (i, j, is14) and the per-pair interaction weight selector
        (intra mask) for ONE model's coordinates x (N, 3)."""
        pr = self.fft.pair_list(x)
        i, j, _ = pr
        intra = torch.as_tensor(
            self.seg[i.cpu().numpy()] == self.seg[j.cpu().numpy()],
            device=self.dev)
        return pr, intra

    def energy(self, X, pairs, intra, active, sc: EMScales):
        """Total EM energy per model (B,), differentiable in X.

        pairs/intra: from pairs_for on the matching model (B must be 1 here,
        or pass batched pairs via energy_batch). active: AIR active mask (B,K).
        """
        b = self.fft.bonded(X)
        w = torch.where(intra, torch.ones_like(intra, dtype=self.dt),
                        torch.full_like(intra, sc.kinter, dtype=self.dt))
        vdw, elec = self.fft.nonbonded(X, pairs, w, w)
        e = b["bond"] + b["angle"] + b["dihe"] + b["impr"] + vdw + elec
        active = torch.as_tensor(np.asarray(active), device=self.dev)
        if self.air.K:
            e = e + self.air.energy(X, active, sc.air_scale, rsw=sc.air_rsw,
                                    asym=sc.air_asym, mrsw=sc.air_mrsw,
                                    masym=sc.air_masym, ceiling=sc.air_ceiling)
        if len(self.cdih.q):
            e = e + self.cdih.energy(X, sc.cdih_scale)
        return e

    def force_fn(self, x, pairs, intra, active, sc):
        """(-grad E, E) for a single model x (N,3). Forces in kcal/mol/A."""
        xr = x.detach().clone().requires_grad_(True)
        e = self.energy(xr[None], pairs, intra, active, sc)
        (g,) = torch.autograd.grad(e.sum(), xr)
        return -g.detach(), float(e.reshape(-1)[0].detach())


def powell_minimize(pot: MDPotential, x0, free_mask, sc: EMScales, active,
                    nstep=200, drop=10.0, c1=1e-4, c2=0.1, gtol=1e-4,
                    restart_every=None, record=False):
    """Minimise one model with Powell-restart Polak-Ribiere(+) CG and a
    strong-Wolfe line search. Fixed atoms (free_mask False) never move.

    The nonbonded pair list is held fixed DURING each line search (so the
    line-search objective phi(a) is smooth) and rebuilt at the start of every
    outer iteration, tracking the moving coordinates. ``drop`` sizes the first
    trial step as in CNS (expected energy decrease on step 1); ``nstep`` is the
    outer-iteration budget; ``gtol`` stops when the gradient RMS is small.

    Returns (x_min, info): info["E"] history, grad_rms, steps, resets.
    """
    dev, dt = pot.dev, pot.dt
    x = x0.detach().clone().to(device=dev, dtype=dt)
    free = torch.as_tensor(np.asarray(free_mask), device=dev).bool()
    act = torch.as_tensor(np.asarray(active)[None], device=dev)
    n_free = int(free.sum())
    if restart_every is None:
        restart_every = max(10, 2 * n_free)     # effectively "on Powell test"

    def grad_at(xx, pairs, intra):
        """(E, g) with g = +dE/dx zeroed on fixed atoms."""
        F, e = pot.force_fn(xx, pairs, intra, act, sc)
        return e, (-F) * free[:, None]

    def rms(g):
        return float((g * g).sum().div(max(1, 3 * n_free)).sqrt())

    pairs, intra = pot.pairs_for(x)
    e, g = grad_at(x, pairs, intra)
    d = -g.clone()
    hist = [e]
    gnorm0 = float(g.norm())
    rms0 = rms(g)
    nreset = 0
    alpha_prev = None
    dphi_prev = None
    for it in range(nstep):
        if rms(g) <= gtol:
            break
        dphi0 = float((g * d).sum())            # phi'(0)
        if dphi0 >= 0:                           # not descent -> steepest
            d = -g.clone()
            dphi0 = float((g * d).sum())
            nreset += 1
        if dphi0 >= 0:
            break
        # fixed pair list for this line search; rebuild to current x
        pairs, intra = pot.pairs_for(x)
        e, g = grad_at(x, pairs, intra)
        dphi0 = float((g * d).sum())
        if dphi0 >= 0:
            d = -g.clone()
            dphi0 = float((g * d).sum())
            nreset += 1

        def phi(a):
            xt = x + a * d
            et, gt = grad_at(xt, pairs, intra)
            return et, gt, float((gt * d).sum())

        # initial trial step: CNS `drop` on step 1, else Nocedal CG guess
        if alpha_prev is None:
            a1 = min(1.0, -2.0 * drop / dphi0)
        else:
            a1 = alpha_prev * dphi_prev / dphi0
            a1 = min(max(a1, 1e-8), 1e3)
        ok = _strong_wolfe(phi, e, dphi0, a1, c1, c2)
        if ok is None:                           # line search failed: stop
            break
        a, e_new, g_new = ok
        x = x + a * d
        # Polak-Ribiere+ with Powell restart
        y = g_new - g
        denom = float((g * g).sum())
        beta = max(0.0, float((g_new * y).sum()) / denom) if denom > 0 else 0.0
        powell = abs(float((g_new * g).sum())) >= 0.2 * float((g_new * g_new).sum())
        if powell or ((it + 1) % restart_every == 0):
            d = -g_new.clone()
            nreset += 1
        else:
            d = -g_new + beta * d
        dphi_prev, alpha_prev = dphi0, a
        g, e = g_new, e_new
        hist.append(e)
    info = {"E": hist if record else [hist[0], hist[-1]], "E0": hist[0],
            "Efinal": hist[-1], "grad_rms": rms(g), "grad_rms0": rms0,
            "gnorm0": gnorm0, "nstep": len(hist) - 1, "nreset": nreset,
            "n_free": n_free}
    return x, info


def _strong_wolfe(phi, phi0, dphi0, a1, c1, c2, amax=1e4, maxit=20):
    """Strong-Wolfe line search (Nocedal & Wright Alg. 3.5 + zoom 3.6).

    phi(a) -> (value, gradient tensor, directional derivative). Returns
    (alpha, phi(alpha), grad(alpha)) or None if no acceptable step is found.
    """
    a_prev, phi_prev = 0.0, phi0
    a = a1
    last = None
    for i in range(maxit):
        val, gt, dphi = phi(a)
        armijo = val <= phi0 + c1 * a * dphi0
        if armijo:
            last = (a, val, gt)                  # best feasible so far
        if (not armijo) or (i > 0 and val >= phi_prev):
            return _zoom(phi, phi0, dphi0, a_prev, phi_prev, a, val, c1, c2)
        if abs(dphi) <= -c2 * dphi0:             # strong Wolfe: accept
            return a, val, gt
        if dphi >= 0:
            return _zoom(phi, phi0, dphi0, a, val, a_prev, phi_prev, c1, c2)
        a_prev, phi_prev = a, val
        if a >= amax:
            return last
        a = min(2.0 * a, amax)
    return last


def _zoom(phi, phi0, dphi0, alo, philo, ahi, phihi, c1, c2, maxit=25):
    for _ in range(maxit):
        a = 0.5 * (alo + ahi)                    # bisection (robust)
        val, gt, dphi = phi(a)
        if val > phi0 + c1 * a * dphi0 or val >= philo:
            ahi, phihi = a, val
        else:
            if abs(dphi) <= -c2 * dphi0:
                return a, val, gt
            if dphi * (ahi - alo) >= 0:
                ahi, phihi = alo, philo
            alo, philo = a, val
        if abs(ahi - alo) < 1e-12:
            return a, val, gt
    return a, val, gt


def zxcgr_minimize(pot: MDPotential, x0, free_mask, sc: EMScales, active,
                   nstep=200, drop=10.0, acc=0.0):
    """CNS ``minimize powell nstep drop`` as Powell's restart conjugate
    gradient ZXCGR (the routine behind CNS POWELL; rigidbody's zxcgr_ref,
    verified call for call on CNS rigid minimisations) over the Cartesian
    coordinates of the free atoms. ``nstep`` = maximum ENERGY EVALUATIONS
    (CNS counts calls, not iterations), ``drop`` = expected first decrease.

    Cross-check vs CNS (scripts/cnstad/t_zx_em.py, dev PeNi4 m1, initial EM):
    final E -1103.8 vs CNS -1112.4, free-atom RMSD 0.012 A to CNS's result;
    CNS's per-call trace is followed from call 5 on (the first trial steps
    differ). The CG+strong-Wolfe ``powell_minimize`` reached -1160.6 / RMSD
    0.063 A: it does several evaluations per iteration, i.e. more work than
    CNS's 200-call budget, so it over-minimises.

    The nonbonded list is rebuilt at every call (energies identical to CNS's
    buffered list). Returns (x_min, info) like powell_minimize.
    """
    from haddock.modules.sampling.rigidbody.gpu.zxcgr_ref import zxcgr

    dev, dt = pot.dev, pot.dt
    X = x0.detach().clone().to(device=dev, dtype=dt)
    fi = torch.as_tensor(np.nonzero(np.asarray(free_mask))[0], device=dev)
    act = torch.as_tensor(np.asarray(active)[None], device=dev)
    hist = []

    def funct(v):
        Xt = X.clone()
        Xt[fi] = torch.as_tensor(v.reshape(-1, 3), device=dev, dtype=dt)
        pairs, intra = pot.pairs_for(Xt)
        F, e = pot.force_fn(Xt, pairs, intra, act, sc)
        hist.append(e)
        return e, (-F[fi]).reshape(-1).cpu().numpy()

    v0 = X[fi].reshape(-1).cpu().numpy()
    v, f, g, ier, nc = zxcgr(funct, v0, acc=acc, maxfn=int(nstep), dfpred=float(drop))
    X[fi] = torch.as_tensor(v.reshape(-1, 3), device=dev, dtype=dt)
    n_free = len(fi)
    info = {"E0": hist[0], "Efinal": float(f), "ncalls": nc, "ier": ier,
            "grad_rms": float(np.sqrt((g * g).sum() / max(1, 3 * n_free))),
            "n_free": n_free}
    return X, info
