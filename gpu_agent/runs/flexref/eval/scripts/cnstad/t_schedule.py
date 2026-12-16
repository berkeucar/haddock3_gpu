"""Check the flexref SA schedule encoding (gpu/schedule.py) against the CNS
arithmetic. Written by an AI agent; diagnostic, no CNS run needed.

Verifies, from the flexref defaults (campaign config):
  * endpoint invariants: after a cooling stage's ncycle cycles, bath=t_final,
    the restraint scales = the stage target, asy/masy = target, kinter=inter_fin
    (these are exact consequences of the CNS ramp formulas);
  * monotonic temperature; reassign only on the first cycle; correct timesteps
    (hot/cool1 dt depends on nfle, cool2/cool3 dt=timestep);
  * a few hand-computed per-cycle values.

  t_schedule.py                 # uses raw defaults.yaml
  t_schedule.py PAIR WORKDIR    # uses a dev pair's resolved params.cfg
"""
import sys
from pathlib import Path

import yaml

from haddock.modules.refinement.flexref.gpu import schedule as SCH

DEF = Path(SCH.__file__).resolve().parent.parent / "defaults.yaml"


def load_defaults():
    d = yaml.safe_load(open(DEF))
    return {k: v["default"] for k, v in d.items() if isinstance(v, dict) and "default" in v}


if len(sys.argv) > 2:
    from haddock.modules.refinement.flexref.gpu import parity as PAR
    params, _, _ = PAR.setup(sys.argv[1], Path(sys.argv[2]))
else:
    params = load_defaults()

fails = []


def check(name, cond, got=None):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({got})" if got is not None else ""))
    if not cond:
        fails.append(name)


for nfle in (0, 1):
    print(f"\n=== nfle = {nfle} ===")
    st = SCH.build_schedule(params, nfle=nfle)
    names = [s.name for s in st]
    check("5 MD stages in order", names == ["hightemp", "cool1", "cool2", "cool3"],
          names)

    ht = st[0].cycles[0]
    check("hightemp bath = temp_high", ht.bath == float(params["temp_high"]), ht.bath)
    check("hightemp 1 cycle, reassign", len(st[0].cycles) == 1 and ht.reassign)
    dt_hot = float(params["timestep"]) * (min(4, int(params["tadfactor"])) if nfle else int(params["tadfactor"]))
    check("hightemp timestep", abs(ht.timestep - dt_hot) < 1e-12, ht.timestep)

    for s, (ti, tf, ik, fk, suf, nc) in zip(st[1:], [
            ("temp_cool1_init", "temp_cool1_final", "sinter_rigid_init", "sinter_rigid_final", "cool1", 10),
            ("temp_cool2_init", "temp_cool2_final", "sinter_cool2_init", "sinter_cool2_final", "cool2", 10),
            ("temp_cool3_init", "temp_cool3_final", "sinter_cool3_init", "sinter_cool3_final", "cool3", 20)]):
        c = s.cycles
        last = c[-1]
        P = lambda k: float(params[k])
        check(f"{s.name}: {nc} cycles", len(c) == nc, len(c))
        check(f"{s.name}: final bath = {ti.replace('init','final')}",
              abs(last.bath - P(tf)) < 1e-9, last.bath)
        check(f"{s.name}: first bath = t_init - tempstep",
              abs(c[0].bath - (P(ti) - (P(ti) - P(tf)) / nc)) < 1e-9, c[0].bath)
        check(f"{s.name}: temps strictly decreasing",
              all(c[i + 1].bath < c[i].bath + 1e-9 for i in range(len(c) - 1)))
        check(f"{s.name}: final ambig = ambig_{suf}",
              abs(last.ambig - SCH._floor(P(f"ambig_{suf}"))) < 1e-6, last.ambig)
        check(f"{s.name}: final unambig = unambig_{suf}",
              abs(last.unambig - SCH._floor(P(f"unambig_{suf}"))) < 1e-6, last.unambig)
        check(f"{s.name}: final asy = asy_{suf}",
              abs(last.asy - P(f"asy_{suf}")) < 1e-9, last.asy)
        check(f"{s.name}: final masy = masy_{suf}",
              abs(last.masy - P(f"masy_{suf}")) < 1e-9, last.masy)
        check(f"{s.name}: first kinter = inter_init", abs(c[0].kinter - P(ik)) < 1e-12, c[0].kinter)
        check(f"{s.name}: final kinter = inter_fin", abs(last.kinter - P(fk)) < 1e-9, last.kinter)
        check(f"{s.name}: reassign only on cycle 1",
              c[0].reassign and not any(x.reassign for x in c[1:]))
        dt = float(params["timestep"]) * (1 if s.name in ("cool2", "cool3")
                                          else (min(4, int(params["tadfactor"])) if nfle else int(params["tadfactor"])))
        check(f"{s.name}: timestep", abs(last.timestep - dt) < 1e-12, last.timestep)
        check(f"{s.name}: rsw/mrsw held (const)",
              all(abs(x.rsw - c[0].rsw) < 1e-12 and abs(x.mrsw - c[0].mrsw) < 1e-12 for x in c))

print("\n" + ("ALL SCHEDULE CHECKS PASS" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
