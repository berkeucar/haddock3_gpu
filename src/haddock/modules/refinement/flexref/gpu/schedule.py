"""The flexref simulated-annealing schedule (temperatures, restraint-scale and
intermolecular-weight ramps, per-stage trees, step counts), extracted from the
CNS recipe for the GPU TAD driver.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This encodes CNS
parameter handling (AI-POLICY.md): the exact per-cycle arithmetic of
``sa_ltad_hightemp/cool1/cool2/cool3.cns`` and how ``flexref.cns`` sets the
timestep. A human must review it against those scripts. The arithmetic is
checked by endpoint invariants in ``scripts/cnstad/t_schedule.py`` (no CNS
run needed); the numbers it drives still need the end-to-end CNS cross-check.

The five stages in order (flexref.cns): initial EM (em.py), hightemp (1 dyna),
cool1, cool2, cool3, final EM. Each MD stage redraws Maxwell velocities at its
own initial bath temperature and runs ``dyna tors`` with ``tcoupling`` at the
cycle temperature. Config keys are the flexref ``defaults.yaml`` names; the CNS
``$SaProtocol``/``$Data`` fields map to them as:

  tadhigh_t=temp_high  t{1,2,3}_{init,final}=temp_cool{1,2,3}_{init,final}
  initiosteps=mdsteps_rigid  cool{1,2,3}_steps=mdsteps_cool{1,2,3}
  inter_init/fin_rigid=sinter_rigid_{init,final}
  inter_init/fin_cool{2,3}=sinter_cool{2,3}_{init,final}
  *_hot/cool1/cool2/cool3 Data scales keep their names (Rswi->rswi, mRswi->mrswi)

Ramps per cooling stage over ``ncycle`` cycles i=1..ncycle, with the dyna in
cycle i run AFTER the update (CNS decrements/scales before the dyna):
  bath_i   = t_init - i*(t_init - t_final)/ncycle        (-> t_final)
  k_i      = k_start * (k_end/k_start)^(i/ncycle)         geometric (-> k_end)
  asy_i    = asy_start + i*(asy_end - asy_start)/ncycle   linear    (-> asy_end)
  kinter_i = inter_init + (i-1)*(inter_fin-inter_init)/(ncycle-1)  (-> inter_fin)
rswitch/mrswitch are set ONCE at the stage top to the PREVIOUS stage's values
and held; the dihedral-restraint scale is the stage's own value, held.
"""
from dataclasses import dataclass


KFLOOR = 0.000001            # CNS replaces a zero restraint scale with this


@dataclass
class Cycle:
    bath: float              # tcoupling bath temperature (K) for this dyna
    unambig: float           # noe scale dist
    ambig: float             # noe scale ambi
    hbond: float             # noe scale hbon
    asy: float
    masy: float
    rsw: float               # rswitch (held through the stage)
    mrsw: float              # mrswitch (held)
    kinter: float            # intermolecular igroup weight (scale_inter)
    dihedral: float          # restraints dihedral scale (held)
    nstep: int               # dyna nstep (calcsteps)
    timestep: float          # ps
    reassign: bool           # redraw/map velocities (first cycle of a stage)
    cooling: bool = False    # energy end and stop test after every cooling cycle


@dataclass
class Stage:
    name: str
    tree: str                # 'fle' | 'side' | 'back'
    t_init: float            # Maxwell init temperature at stage start (K)
    cycles: list


# (name, tree, ncycle, t_init_key, t_final_key, steps_key,
#  inter_init_key, inter_fin_key, start_suffix, end_suffix, rsw_suffix,
#  tadfactor_mode)  --  start/end suffix select the *_<suffix> Data scales;
#  rsw_suffix is the previous stage whose rswi/mrswi are held.
_COOL = [
    ("cool1", "fle", 10, "temp_cool1_init", "temp_cool1_final", "mdsteps_cool1",
     "sinter_rigid_init", "sinter_rigid_final", "hot", "cool1", "hot", "cap4"),
    ("cool2", "side", 10, "temp_cool2_init", "temp_cool2_final", "mdsteps_cool2",
     "sinter_cool2_init", "sinter_cool2_final", "cool1", "cool2", "cool1", "one"),
    ("cool3", "back", 20, "temp_cool3_init", "temp_cool3_final", "mdsteps_cool3",
     "sinter_cool3_init", "sinter_cool3_final", "cool2", "cool3", "cool2", "one"),
]


def _tadfactor(mode, tadfactor, nfle):
    if mode == "cap4":
        return min(4, tadfactor) if nfle > 0 else tadfactor
    if mode == "one":
        return 1
    return tadfactor


def _floor(v):
    return KFLOOR if v == 0 else v


def build_schedule(params, nfle=0):
    """Full annealing schedule (list of Stage) for the campaign parameters.

    `params`: flat dict of flexref config values (as from parity.setup).
    `nfle`: number of fully flexible segments (affects the hot/cool1 timestep).
    """
    def p(k):
        return float(params[k])

    tadf = int(params.get("tadfactor", 8))
    ts = p("timestep")
    stages = []

    # ---- hightemp: a single dyna at tadhigh_t, all scales at *_hot ----------
    dt_hot = ts * _tadfactor("cap4", tadf, nfle)
    th = p("temp_high")
    # flexref.cns gates topology creation and all draws on the raw count,
    # before the cooling scripts truncate steps per cycle.
    if int(params["mdsteps_rigid"]) > 0:
        stages.append(Stage("hightemp", "fle", th, [Cycle(
            bath=th, unambig=p("unambig_hot"), ambig=p("ambig_hot"),
            hbond=p("hbond_hot"), asy=p("asy_hot"), masy=p("masy_hot"),
            rsw=p("rswi_hot"), mrsw=p("mrswi_hot"), kinter=p("sinter_rigid_init"),
            dihedral=p("dihedrals_hot"), nstep=int(params["mdsteps_rigid"]),
            timestep=dt_hot, reassign=True)]))

    # ---- cooling stages -----------------------------------------------------
    for (name, tree, nc, tik, tfk, stepk, iik, ifk, s0, s1, rswk, tmode) in _COOL:
        if int(params[stepk]) <= 0:
            continue
        dt = ts * _tadfactor(tmode, tadf, nfle)
        t_init, t_final = p(tik), p(tfk)
        tempstep = (t_init - t_final) / nc
        nstep = int(p(stepk)) // nc
        ii, ifn = p(iik), p(ifk)
        interstep = (ifn - ii) / (nc - 1) if nc > 1 else 0.0
        u0, u1 = _floor(p(f"unambig_{s0}")), _floor(p(f"unambig_{s1}"))
        a0, a1 = _floor(p(f"ambig_{s0}")), _floor(p(f"ambig_{s1}"))
        h0, h1 = _floor(p(f"hbond_{s0}")), _floor(p(f"hbond_{s1}"))
        asy0, asy1 = p(f"asy_{s0}"), p(f"asy_{s1}")
        masy0, masy1 = p(f"masy_{s0}"), p(f"masy_{s1}")
        rsw, mrsw = p(f"rswi_{rswk}"), p(f"mrswi_{rswk}")
        dih = p(f"dihedrals_{s1}")
        ufac, afac, hfac = (u1 / u0) ** (1 / nc), (a1 / a0) ** (1 / nc), (h1 / h0) ** (1 / nc)
        cyc = []
        for i in range(1, nc + 1):
            cyc.append(Cycle(
                bath=t_init - i * tempstep,
                unambig=u0 * ufac ** i, ambig=a0 * afac ** i, hbond=h0 * hfac ** i,
                asy=asy0 + i * (asy1 - asy0) / nc,
                masy=masy0 + i * (masy1 - masy0) / nc,
                rsw=rsw, mrsw=mrsw,
                kinter=ii + (i - 1) * interstep,
                dihedral=dih, nstep=nstep, timestep=dt, reassign=(i == 1), cooling=True))
        stages.append(Stage(name, tree, t_init, cyc))
    return stages
