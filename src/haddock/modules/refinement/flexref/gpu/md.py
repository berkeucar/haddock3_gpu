"""The flexref simulated-annealing driver (CNS ``flexref.cns`` body) on GPU:
initial EM -> hightemp -> cool1 -> cool2 -> cool3 -> final EM, driving the TAD
integrator (tad.py) through the schedule (schedule.py) with per-stage torsion
trees (tad_topology.py) and the EM minimiser (em.py).

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This is the docking
refinement protocol itself (AI-POLICY.md): the order of operations, which
energy/restraint scales act in each stage, the per-stage tree rebuilds, and
the velocity handling. Each constituent piece is validated on its own
(em.py / tad.maxwell_u+tcoupling / schedule.py -- see the scripts/cnstad
checks and TAD_NOTES); THIS wiring and the end-to-end trajectory are NOT yet
checked against CNS (needs a CNS run; deferred until the baseline frees the
hpce705 cores). A human must review.

Velocity handling (production path): at each stage start CNS redraws Maxwell
velocities at the stage bath (``do (v=maxwell(bath))`` + ``reassign``); the GPU
equivalent is ``tad.maxwell_u`` at the stage ``t_init`` for the stage's tree.
Within a stage velocities carry between cycles (reassign=FALSE). CNS's
``cns_reassign`` (Cartesian->torsion map) is therefore NOT needed here -- it is
only for a deterministic CNS-vs-GPU trajectory check (TAD_NOTES).
"""
import numpy as np
import torch

from . import em as EM
from . import energy as EN
from . import schedule as SCH
from . import ssdihed as SSD
from . import tad as TAD
from . import tad_topology as TT

SAPROTOCOL_MASS = 100.0   # flexref.cns $Saprotocol.mass (all atoms)
SAPROTOCOL_FBETA = 100.0  # flexref.cns $Saprotocol.fbeta (all atoms)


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


def run_stage(sysm, pot, active, X0, t_init, cycles, fbeta, rebuild_every=8,
              generator=None, record=None):
    """Run one SA stage (list of Cycle) with the TAD integrator + tcoupling.

    sysm: TADSystem for this stage's tree. X0 (1,N,3): starting coordinates.
    Returns final coordinates (1,N,3). Velocities are drawn Maxwell at t_init
    for the first cycle and carried across cycles.
    """
    quat, com, theta = sysm.setup(X0)
    R, t, a, u = sysm.frames(quat, com, theta)
    S = sysm.motion_subspace(a, u)
    Ig = sysm.inertias(sysm.coords(R, t))
    uu = TAD.maxwell_u(sysm, Ig, S, t_init, generator=generator)
    dq, dc, dth = sysm.ydot_from_u(quat, com, uu)
    state = TAD.TADState(quat.clone(), com.clone(), theta.clone(), dq, dc, dth)

    cache = {"pairs": None, "intra": None, "sc": None, "active": active, "step": 0}

    def force_fn(x):
        # pairs held fixed within a TAD step (all 4 RKN evals), rebuilt every
        # `rebuild_every` steps from the step's current coordinates
        if cache["pairs"] is None or (cache["step"] % rebuild_every == 0):
            cache["pairs"], cache["intra"] = pot.pairs_for(x[0])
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
        if record is not None:
            xx, E, KE = info
            T = 2.0 * float(KE[0]) / (sysm.ndof * TAD.KBOLTZ)
            record.append((cyc.bath, float(E[0]), T))
    R, t, a, u = sysm.frames(*state.y)
    return sysm.coords(R, t)


def run_protocol(ff, gt, params, X0, seed, nfle=0, fbeta=100.0, fle=None,
                 segids=("A", "B"), masses=None, device="cpu",
                 dtype=torch.float64, nem=None, seed_rng=0, record=None):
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
    active = gt.active(seed)
    g = torch.Generator().manual_seed(seed_rng)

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
    _, store5 = build_tree(ff, sel, X[0].cpu().numpy(), list(segids), fle, "back")
    free = EM.free_atom_mask(ff.top.atoms, store5)
    sc_em = EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]),
                        air_rsw=1.0, air_asym=2.0, air_mrsw=1.0, air_masym=-0.1,
                        air_ceiling=1000.0, cdih_scale=SSD.SS_SCALE)
    if nemsteps > 0:
        X, out["em_initial"] = EM.zxcgr_minimize(pot, X[0], free, sc_em, active,
                                                  nstep=nemsteps, drop=10.0)
        X = X[None]

    # ---- hightemp + cool1 + cool2 + cool3 -----------------------------------
    for st in sched:
        rec = [] if record is not None else None
        tree, _ = build_tree(ff, sel, X[0].cpu().numpy(), list(segids), fle, st.tree)
        sysm = TAD.TADSystem(tree, masses, device=device, dtype=dtype)
        cyc = [c.__class__(**{**c.__dict__, "nstep": min(c.nstep, nem)})
               for c in st.cycles] if nem is not None else st.cycles
        X = run_stage(sysm, pot, active, X, st.t_init, cyc, fbeta,
                      generator=g, record=rec)
        if record is not None:
            out["records"][st.name] = rec

    # ---- final EM: flex_segment_back again, cool3 scales, kinter=1 ----------
    last = sched[-1].cycles[-1]
    _, store5 = build_tree(ff, sel, X[0].cpu().numpy(), list(segids), fle, "back")
    free = EM.free_atom_mask(ff.top.atoms, store5)
    sc_fin = EM.EMScales(kinter=1.0, air_scale=last.ambig, air_rsw=last.rsw,
                         air_asym=last.asy, air_mrsw=last.mrsw, air_masym=last.masy,
                         air_ceiling=1000.0, cdih_scale=last.dihedral)
    if nemsteps > 0:
        X, out["em_final"] = EM.zxcgr_minimize(pot, X[0], free, sc_fin, active,
                                                nstep=nemsteps, drop=10.0)
        X = X[None]

    out["X"] = X[0]
    return out
