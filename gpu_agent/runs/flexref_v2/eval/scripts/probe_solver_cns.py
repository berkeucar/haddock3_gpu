"""CPU-only, one-step CNS controls for human review. AI-written.

No experiment runs on import. Explicit --cns uses only fixed numbered
graphs and the two fingerprinted development examples. Never reads a
validation directory. Never changes the integrator or accepts a failed step.
"""
import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]
GA = ROOT.parents[1]
FIXTURES = ROOT.parent / "flexref/eval/scripts/cnstad"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import t_solver_offline as solver
    from solver_trace import SolverTrace, spectrum

REF = runpy.run_path(str(FIXTURES / "probe_references.py"))
V = REF["VELOCITY"]
BASE = V["BASE"]
AUDIT = runpy.run_path(str(FIXTURES / "audit_reassignment.py"))
require = BASE["require"]


def preflight():
    require(HERE.resolve(strict=True) == HERE and GA == BASE["GA"], "unexpected checkout")
    guard = runpy.run_path(str(GA / "hooks/guard.py"))
    reasons = guard["blockers"]()
    require(not reasons, str(reasons))
    jobs = json.loads((GA / "state/ledger.json").read_text())["jobs"]
    require(jobs["9987046"]["result"] == "fail" and
            all(job.get("result") in ("success", "fail") for job in jobs.values()),
            "expected closed validation 2 and no open jobs")
    require(BASE["verified"](BASE["BINARY"]).hex() == BASE["BINARY_SHA"],
            "CNS differs from 3105ef38")


def zero_determinant(text, path):
    if "%SWEEPOUT2 error encountered: THERE IS A ZERO DETERMINANT" not in text:
        return False
    require(text.count("%") == text.count("Program stopped at:") == 1 and
            text.lower().count("error") == 1 and "Program will stop immediately" in text and
            not re.search(r"\bstep=|fatal|\b(?:nan|inf|infinity)\b", text, re.I) and
            not list(path.glob("[xv]1*.pdb")), "ambiguous CNS abort")
    return True


def reference(group, bonds, x, stage, seed, dt, roots, tree, plan):
    """Reuse the audited, zero-force CNS input and vector decoders."""
    script = V["commands"](group, bonds, stage, dt, seed=seed)
    preflight()
    with TemporaryDirectory(dir=ROOT, prefix="offline-cns-") as tmp:
        path = Path(tmp)
        (path / "graph.mtf").write_text(BASE["graph_mtf"](group, bonds))
        (path / "points.pdb").write_text(V["points"](group, x))
        text = subprocess.run(
            ["/usr/bin/nice", "-n", "19", "/usr/bin/prlimit", "--cpu=4:5", "--core=0",
             "--", str(BASE["BINARY"])], input=script, text=True, cwd=path,
            env={"OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=16, check=True).stdout
        # A real CNS abort can return process status zero. Only the deliberate
        # singular control may record this outcome, never as a completed step.
        if zero_determinant(text, path):
            (observed, edges), = AUDIT["topology_dumps"](text)
            AUDIT["check_prediction"](roots, tree, observed, edges)
            REF["check_links"](tree, plan, text, edges)
            x0, v0 = (V["read_dump"](path, key, group) for key in ("x0", "v0"))
            require(np.max(np.abs(x - x0)) <= 1e-10, "CNS input geometry changed")
            return x0, v0, None, None
        observed, edges = BASE["check_output"](text, group, bonds, AUDIT)
        AUDIT["check_prediction"](roots, tree, observed, edges)
        REF["check_links"](tree, plan, text, edges)
        V["check_step"](text, tree.ndof)
        x0, v0, x1, v1 = [V["read_dump"](path, key, group)
                          for key in ("x0", "v0", "x1", "v1")]
    require(np.max(np.abs(x - x0)) <= 1e-10, "CNS input geometry changed")
    moved = np.max(np.abs(x1 - x0)) > 1e-10
    require(moved == bool(dt), "unexpected CNS displacement")
    return x0, v0, x1, v1


class RedundantPivot(FloatingPointError):
    """Only a confirmed factorization failure in the negative control is expected."""


def batched(tree, plan, x, v, stage, dt):
    """Replay the identical Cartesian input in the production batched tree on CPU."""
    tad = solver.tad
    system = solver.bm.BT.TADBatchTree([tree], np.full(len(x), 100.), device="cpu")
    pos = system.setup(torch.from_numpy(x[None]))
    _, _, a, u = system.frames(*pos)
    qd = tad.cns_reassign(system, plan, x, v, a[0].numpy(), u[0].numpy(), model=0)
    rates = torch.from_numpy(qd[None])
    state = tad.TADState(*pos, *system.ydot_from_u(*pos[:2], rates))
    _, S, _, Ig = solver.inputs(system, state)
    spec = spectrum(system.mass_matrix(Ig, S)[0], system.valid[0])
    if dt:
        trace = SolverTrace(system)
        trace.begin(V["STAGES"][stage][0], 1, 1, "eager")
        try:
            with trace.observe():
                tad.rkn4_step(system, state, dt, lambda y: (torch.zeros_like(y), None))
        except FloatingPointError as exc:
            report = trace.report(accepted=False)
            print("rejected", report, flush=True)
            if (len(report["first"]) == 1 and report["first"][0]["info"] > 0
                    and report["first"][0]["issues"] == ["factorization", "solver flag"]):
                raise RedundantPivot(str(exc)) from exc
            raise
        report = trace.report(accepted=True)
        require(not report["first"], "unexpected nonfinite diagnostic")
    R, t, a, u = system.frames(*state.y)
    xyz = system.coords(R, t)
    vel = system.u_from_ydot(*state.y[:2], *state.yd)
    bodies = system.body_velocities(system.motion_subspace(a, u), vel)
    vec = bodies[system.bi, system.group]
    cart = torch.cross(vec[..., :3], xyz, dim=-1) + vec[..., 3:]
    return (xyz[0].numpy(), cart[0].numpy()), spec


def compare(label, group, bonds, x, stage, seed, *, redundant=False):
    roots, tree, plan = REF["prepare"](AUDIT, group, bonds)
    print(label, "groups", tree.ngroups, "joints", tree.njoints, "dof", tree.ndof,
          flush=True)
    initial = None
    for dt in (0., V["DT"]):
        x0, v0, x1, v1 = reference(group, bonds, x, stage, seed, dt, roots, tree, plan)
        if initial is None:
            initial = v0
        else:
            require(np.array_equal(v0, initial), "changed CNS starting velocity")
        if v1 is None:
            print("dt", dt, "CNS ABORT zero determinant, status 0", flush=True)
            require(redundant, "CNS aborted on full-rank control")
        else:
            print("dt", dt, "CNS max |v|", float(np.abs(v1).max()), flush=True)
        try:
            predicted, spec = batched(tree, plan, x0, v0, stage, dt)
        except RedundantPivot:
            if not (redundant and dt):
                raise
            continue
        if v1 is None:
            print(spec, "no CNS comparison available", flush=True)
            continue
        errors = V["errors"]((x1, v1), predicted, tree.ndof)
        print(spec, "errors", errors, "alarm", bool(V["alarm"](errors)), flush=True)
        if not redundant:
            require(not V["alarm"](errors), "disagreement on a full-rank control")


def run():
    preflight()
    group = np.array([1, 1, 1, 2, 3, 4, 4, 4])
    bonds = [(i, i + 1) for i in range(1, 8)]
    for bend in (.25, .001, 0.):
        for shift in (0., 1., 10., 50.):
            x = solver.points(shift, bend)
            rank = np.linalg.matrix_rank(solver.jacobian(x))
            require(rank == (9 if bend else 8), "unexpected Cartesian rank")
            compare(f"bend {bend} shift {shift} rank {rank}", group, bonds, x, 3, 13,
                    redundant=rank < 9)
    for spec in BASE["ARCHIVES"][:2]:
        graphs = list(BASE["archive"](AUDIT, *spec))
        x = V["geometry"](spec)
        for stage in (2, 3):
            _, group, bonds, _, bases, edges = graphs[stage - 1]
            roots, tree, _ = REF["prepare"](AUDIT, group, bonds)
            AUDIT["check_prediction"](roots, tree, bases, edges)
            compare(f"{spec[1]} cool{stage}", group, bonds, x, stage, 7243 + stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cns", action="store_true", required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    run()
