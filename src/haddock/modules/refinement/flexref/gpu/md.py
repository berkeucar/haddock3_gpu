"""The flexref simulated-annealing driver (CNS ``flexref.cns`` body) on GPU:
initial EM -> hightemp -> cool1 -> cool2 -> cool3 -> final EM, driving the TAD
integrator (tad.py) through the schedule (schedule.py) with per-stage torsion
trees (tad_topology.py) and the EM minimiser (em.py).

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This is the docking
refinement protocol itself (AI-POLICY.md): the order of operations, which
energy/restraint scales act in each stage, the per-stage tree rebuilds, and
the velocity handling. See VELOCITY_REFERENCE.md for the CPU checks.
Full trajectories remain unverified. Each enabled stage draws Cartesian
velocities at its initial bath and maps them onto the current tree.
Within a stage velocities carry between cycles (reassign=FALSE).
"""
from typing import Sequence

import numpy as np
import torch

from . import em as EM
from . import energy as EN
from . import schedule as SCH
from . import ssdihed as SSD
from . import tad as TAD
from . import tad_topology as TT
from .velocity import VelocityStream

SAPROTOCOL_MASS = 100.0   # flexref.cns $Saprotocol.mass (all atoms)
SAPROTOCOL_FBETA = 100.0  # flexref.cns $Saprotocol.fbeta (all atoms)
LIST_TOLERANCE = 0.5     # read_param.cns, all-atom nbonds tolerance in Å


def build_tree(ff, sel, x, segids, fle, mode):
    """Torsion tree + per-atom store5 for one stage mode ('fle'/'side'/'back')
    at coordinates x (N, 3)."""
    store5 = TT.store5(sel, x, segids, fle, mode)
    lab = TT.torsiontop_groups(ff.top, store5, segids)
    return TT.build_tree(ff, lab), store5


def _scales(cyc):
    """EMScales / MD energy scales for one schedule Cycle. The single AIR class
    (ambiguous restraints) takes the ambig scale; dist/hbond classes are not
    modelled for the dev systems (ambig tbl only), as in parity.py."""
    return EM.EMScales(kinter=cyc.kinter, air_scale=cyc.ambig, air_rsw=cyc.rsw,
                       air_asym=cyc.asy, air_mrsw=cyc.mrsw, air_masym=cyc.masy,
                       air_ceiling=1000.0, cdih_scale=cyc.dihedral)


def stage_state(system, X, bonds, streams: Sequence[VelocityStream], t_init, cycles, *, new_topology):
    """Set up fresh frames and apply CNS reassignment once per active stage.

    Use the same host float64 projection for the scalar driver and each
    real batch row. Only the resulting generalized rates go into the
    integrator. No draws or stage setup occur inside a CUDA graph.
    """
    if not cycles or not cycles[0].reassign or any(c.reassign for c in cycles[1:]):
        raise ValueError("expected reassignment on the first cycle only")
    batched = hasattr(system, "trees")
    trees = system.trees if batched else [system.tree]
    if len(streams) != len(trees) or len(X) != len(trees):
        raise ValueError("expected one velocity stream and tree per model")
    quat, com, theta = system.setup(X)
    _, _, a, u = system.frames(quat, com, theta)
    x, mass, points, axes = (v.detach().cpu().double().numpy() for v in (X, system.m, a, u))
    rates = []
    for i, (tree, stream) in enumerate(zip(trees, streams)):
        # A free base without descendants needs three noncollinear
        # points. Roundoff can make a singular inertia appear positive.
        for base in tree.bases:
            if not np.any(np.asarray(tree.parent) == base):
                coords = x[i, np.asarray(tree.group) == base]
                if (not np.isfinite(coords).all() or len(coords) < 3
                        or np.linalg.matrix_rank(coords - coords[0]) < 2):
                    raise ValueError(f"degenerate isolated base {base} in model {i}")
        plan = TAD.reassign_plan(tree, bonds)
        v = stream.cartesian(tree, mass, t_init, new_topology=new_topology)
        rates.append(TAD.cns_reassign(system, plan, x[i], v, points[i], axes[i],
                                      model=i if batched else None))
    uu = torch.as_tensor(np.stack(rates), device=X.device, dtype=X.dtype)
    dq, dc, dth = system.ydot_from_u(quat, com, uu)
    if not all(torch.isfinite(v).all() for v in (com, dq, dc, dth)):
        raise FloatingPointError("non-finite state after CNS velocity reassignment")
    return TAD.TADState(quat.clone(), com.clone(), theta.clone(), dq, dc, dth)


def check_cooling_energy(energy):
    """CNS sa_ltad_cool{1,2,3}.cns stops above this total potential."""
    # Float32 rounds the integer limit up to 100,000,000.
    bad = (~torch.isfinite(energy) | (energy.double() > 99_999_999)).reshape(len(energy), -1).any(1)
    if bad.any():
        raise FloatingPointError(f"invalid cooling energy in models {bad.nonzero().flatten().tolist()}")


def run_stage(sysm, pot, active, X0, t_init, cycles, fbeta, rebuild_every=8,
              *, stream, bonds, new_topology=True, record=None):
    """Run one SA stage (list of Cycle) with the TAD integrator + tcoupling.

    sysm: TADSystem for this stage's tree. X0 (1,N,3): starting coordinates.
    Returns final coordinates (1,N,3). Velocities are drawn Maxwell at t_init
    for the first cycle and carried across cycles.
    """
    state = stage_state(sysm, X0, bonds, [stream], t_init, cycles, new_topology=new_topology)

    cache = {"pairs": None, "intra": None, "sc": None, "active": active, "step": 0,
             "reference": None}

    def force_fn(x):
        # Keep the periodic rebuild, but check intermediate positions too.
        if not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite RKN force position")
        if (cache["pairs"] is None or cache["step"] % rebuild_every == 0 or
                (x - cache["reference"]).square().sum(-1).amax() > LIST_TOLERANCE ** 2):
            cache["pairs"], cache["intra"] = pot.pairs_for(x[0])
            cache["reference"] = x.detach().clone()
        xr = x.detach().clone().requires_grad_(True)
        e = pot.energy(xr, cache["pairs"], cache["intra"], cache["active"], cache["sc"])
        (g,) = torch.autograd.grad(e.sum(), xr)
        return -g.detach(), e.detach()

    for cyc in cycles:
        cache["sc"] = _scales(cyc)
        cache["pairs"] = None                     # fresh list at each cycle
        for _ in range(cyc.nstep):
            info = TAD.rkn4_step(sysm, state, cyc.timestep, force_fn,
                                 gamma=fbeta, T0=cyc.bath)
            cache["step"] += 1
        if cyc.cooling:
            R, t, _, _ = sysm.frames(*state.y)
            end = sysm.coords(R, t)
            pairs, intra = pot.pairs_for(end[0])
            check_cooling_energy(pot.energy(end, pairs, intra, active, cache["sc"]))
        if record is not None and cyc.nstep > 0:
            xx, E, KE = info
            T = 2.0 * float(KE[0]) / (sysm.ndof * TAD.KBOLTZ)
            record.append((cyc.bath, float(E[0]), T))
    R, t, a, u = sysm.frames(*state.y)
    X = sysm.coords(R, t)
    if not torch.isfinite(X).all():
        raise FloatingPointError("non-finite coordinates after flexref stage")
    return X


def run_protocol(ff, gt, params, X0, seed, nfle=0, fbeta=100.0, fle=None,
                 segids=("A", "B"), masses=None, device="cpu",
                 dtype=torch.float64, nem=None, record=None):
    """Full flexref protocol for ONE model. X0 (N,3) numpy/tensor start coords
    (rigidbody output). gt: a parity.GPUTerms (provides fft, air, seg). Returns
    dict with 'X' final coordinates and per-stage energy/T records.

    `nem` overrides nemsteps / stage step counts for a fast smoke test.
    """
    fle = fle or []
    # flexref.cns: `do (mass=$Saprotocol.mass) (all)` with $Saprotocol.mass=100
    # -- CNS runs the TAD with EVERY atom at mass 100 (uniform TAD masses),
    # not the topology masses. Using real masses would speed the dynamics up
    # ~sqrt(100/<m>) at the same bath temperature.
    if masses is None:
        masses = np.full(len(ff.top.atoms.mass), SAPROTOCOL_MASS)
    sel = TT.Sel(ff.top)
    # ssdihed=alphabeta backbone restraints, built on the INPUT structure (CNS
    # runs protein-ss-restraints-alpha-beta.cns before the initial EM)
    if str(params.get("ssdihed", "none")) == "alphabeta":
        q, k, p0, er = SSD.build(ff.top.atoms, np.asarray(X0, float).reshape(-1, 3),
                                 list(segids), float(params.get("error_dih", 10.0)))
    elif str(params.get("ssdihed", "none")) in ("none", "", "None"):
        q, k, p0, er = [], [], [], []
    else:
        raise NotImplementedError(f"ssdihed={params.get('ssdihed')}")
    cdih = EN.CDIH(q, k, p0, er, device=device, dtype=dtype)
    pot = EM.MDPotential(gt.fft, gt.air, cdih, device=device, dtype=dtype)
    active, stream = gt.partition.draw(seed)

    X = torch.as_tensor(np.asarray(X0), device=device, dtype=dtype)
    if X.ndim == 2:
        X = X[None]
    out = {"records": {}}

    sched = SCH.build_schedule(params, nfle=nfle)
    nemsteps = int(params.get("nemsteps", 200)) if nem is None else nem

    # ---- initial EM: flex_segment_back mask, kinter=1 ------------------------
    # Runs BEFORE any sa_ltad script, so the NOE soft-square parameters are
    # still read_data.cns's defaults (rswitch 1.0, asymptote 2.0, masymptote
    # -0.1, mrswitch 1.0, ceiling 1000); only the class scale was set (to
    # ambig_hot) just before. The CDIH scale is the ss script's 200.
    sc_em = EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]),
                        air_rsw=1.0, air_asym=2.0, air_mrsw=1.0, air_masym=-0.1,
                        air_ceiling=1000.0, cdih_scale=SSD.SS_SCALE)
    if nemsteps > 0:
        store5 = TT.store5(sel, X[0].cpu().numpy(), list(segids), fle, "back")
        free = EM.free_atom_mask(ff.top.atoms, store5)
        X, out["em_initial"] = EM.zxcgr_minimize(pot, X[0], free, sc_em, active,
                                                  nstep=nemsteps, drop=10.0)
        X = X[None]

    # ---- hightemp + cool1 + cool2 + cool3 -----------------------------------
    tree = None
    for st in sched:
        rec = [] if record is not None else None
        new_topology = st.name != "cool1" or tree is None
        if new_topology:
            tree, _ = build_tree(ff, sel, X[0].cpu().numpy(), list(segids), fle, st.tree)
        sysm = TAD.TADSystem(tree, masses, device=device, dtype=dtype)
        cyc = [c.__class__(**{**c.__dict__, "nstep": min(c.nstep, nem)})
               for c in st.cycles] if nem is not None else st.cycles
        X = run_stage(sysm, pot, active, X, st.t_init, cyc, fbeta,
                      stream=stream, bonds=ff.top.bonds, new_topology=new_topology, record=rec)
        if record is not None:
            out["records"][st.name] = rec

    # ---- final EM: retain the last active scales, or initial if no MD --------
    if nemsteps > 0:
        store5 = TT.store5(sel, X[0].cpu().numpy(), list(segids), fle, "back")
        free = EM.free_atom_mask(ff.top.atoms, store5)
        sc_fin = final_em_scales(sched, sc_em)
        X, out["em_final"] = EM.zxcgr_minimize(pot, X[0], free, sc_fin, active,
                                                nstep=nemsteps, drop=10.0)
        X = X[None]

    out["X"] = X[0]
    return out


def final_em_scales(sched, initial):
    if not sched:
        return initial
    return _scales(sched[-1].cycles[-1])
