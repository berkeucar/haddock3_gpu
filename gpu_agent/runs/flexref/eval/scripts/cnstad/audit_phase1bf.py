"""Reproduce Phase 1B-F review observations at e2eb23b5 on CPU.

AI-written diagnostic for human review. Prints measurements, never a
campaign verdict. Uses synthetic points, dummy records and a disposable
checkout with a simulated scheduler. Does not invoke CNS or a GPU.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GA = HERE.parents[4]
sys.path[:0] = [str(HERE), str(GA / "tests"), str(GA / "analysis")]
from t_velocity_batch_offline import GPU, batch, bm, chain, md, parameters, rigid_pair, tad
from t_partition_drivers_offline import LOCAL, energy, parity
from test_validation import Validation
from validation_attempt import outputs


def minimization():
    """Hold the first row's objective and mask fixed, varying its neighbors."""
    ff, _, x = chain()
    ff.top.atoms.name = ["C"] * len(x)
    ff.top.atoms.resname = ["Z"] * len(x)
    p = parameters(mdsteps_rigid=0, mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0)
    solver = GPU.parents[2] / "sampling/rigidbody/gpu/zxcgr_batch.py"

    def quadratic(X, pairs, scales):
        force = torch.zeros_like(X)
        force[:, 0, 0] = 1 - X[:, 0, 0]
        return 0.5 * force[:, 0, 0] ** 2, force

    # Restore the real solver in the existing zero-force unit test fixture.
    with patch.object(bm, "BatchZXCGR", runpy.run_path(str(solver))["BatchZXCGR"]):
        for counts in ([1], [1, 1], [1, 2], [2, 1]):
            X = np.zeros((len(counts), len(x), 3))
            driver = batch(ff, p, X, [12345] * len(counts))
            driver._store5 = lambda *args: [np.arange(len(x)) < n for n in counts]
            driver.pot.needs_rebuild = lambda *args: False
            driver.pot.energy_forces = quadratic
            final, report = driver.run(nem=10)
            print("free", counts, "x0", final[:, 0, 0].tolist(),
                  "final energy", report["em_final"]["Efinal"].tolist(),
                  "solver codes", report["em_final"]["ier"].tolist())


def integration():
    ff, tree, x = chain()
    masses = ff.top.atoms.mass
    st = md.SCH.build_schedule(parameters())[0]

    def step(system, points):
        state = md.stage_state(system, torch.from_numpy(points[None]), ff.top.bonds,
                               [md.VelocityStream(13)], st.t_init, st.cycles, new_topology=True)
        tad.rkn4_step(system, state, 1e-7, lambda X: (torch.zeros_like(X), X.new_zeros(len(X))))
        R, t, _, _ = system.frames(*state.y)
        return bool(torch.isfinite(system.coords(R, t)).all())

    for system in (tad.TADSystem(rigid_pair(), masses), bm.BT.TADBatchTree([rigid_pair()], masses)):
        try:
            print(type(system).__name__, "no joints, finite step", step(system, x))
        except IndexError as exc:
            print(type(system).__name__, "no joints", type(exc).__name__, str(exc))

    def high_energy(X, *args, **kwargs):
        return X.new_full((len(X),), 100_000_000.), torch.zeros_like(X)

    p = parameters(mdsteps_rigid=0, mdsteps_cool2=0, mdsteps_cool3=0)
    driver = batch(ff, p, x[None], [13])
    driver.pot.energy_forces = high_energy
    with patch.object(md, "build_tree", return_value=(tree, None)):
        _, result = driver.run()
    print("constant energy 100000000, completed cool1 cycles", len(result["records"]["cool1"]))

    # Observe status without substituting a factorization result. The first
    # group is collinear, so one of its rotations is unobservable.
    x[:4] = np.arange(4)[:, None] + np.array([0.1, 0.05, 0.8])
    original = torch.linalg.cholesky_ex
    codes = []

    def observe(matrix):
        L, info = original(matrix)
        codes.append(int(info[0]))
        return L, info

    with patch.object(torch.linalg, "cholesky_ex", observe):
        finite = step(bm.BT.TADBatchTree([rigid_pair()], masses), x)
    print("collinear group, factorization codes", codes, "finite step", finite)

    p = parameters(sinter_rigid_init=0.001, sinter_rigid_final=0.001,
                   mdsteps_cool2=0, mdsteps_cool3=0, ambig_hot=0)
    sched = md.SCH.build_schedule(p)
    print("last cycle kinter", sched[-1].cycles[-1].kinter,
          "final minimization kinter", bm.final_em_scales(sched, p).kinter)
    print("hot scale requested", p["ambig_hot"], "scheduled", sched[0].cycles[0].ambig)


def unmatched_endpoint():
    ff, _, x = chain()
    ff.top.atoms.name = ["X"] * len(x)
    with patch.dict(sys.modules, LOCAL), patch.object(
            Path, "read_text", return_value="assign (name X) (name MISSING) 1 0 0"):
        records = parity._read_ambiguous("dummy.tbl", ff.top.atoms)
    air = energy.AIR(records)
    coords = torch.from_numpy(np.stack([x, x]))
    values = air.energy(coords, torch.tensor([[True], [False]]), 1.)
    print("unmatched endpoint, records", air.K, "active and inactive energies", values.tolist())


def gate_checks(fixture):
    """Inspect arithmetic separately from the real gate's provenance check."""
    (fixture.root / "panels/dev_pairs.txt").write_text("dev_a\ndev_b\n")
    for term in ("bsa", "score"):
        frame = fixture.parity_table()
        mask = frame.term == term
        index = frame.loc[mask, "model"]
        frame["gpu"] = frame.gpu.astype(float)
        if term == "bsa":
            frame.loc[mask, "cns"] = 1000 + index
            frame.loc[mask, "gpu"] = 1006 + index
        else:
            frame.loc[mask, "cns"] = 2
            frame.loc[mask, "gpu"] = 2 + (index % 2) * 0.1
        csv = fixture.root / f"{term}.csv"
        frame.to_csv(csv, index=False)
        args = SimpleNamespace(stage="flexref", out=fixture.root / term, parity=csv)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
            fixture.e.cmd_parity(args)
        result = json.loads((args.out / "parity.json").read_text())
        print("synthetic", term, result["verdict"], next(r for r in result["rows"] if r["term"] == term))

    # The existing end-to-end fixture runs 'true' in a temporary repository.
    # The complete table below is first created after that job is finalized.
    dummy, dev, cli = fixture.gate_fixture("flexref")
    table = dev / "parity.csv"
    job = json.loads((dummy.state / "ledger.json").read_text())["jobs"]["320"]
    print("stub", job["desc"].strip(), job["result"], "table exists at completion", table.exists())
    fixture.parity_table().to_csv(table, index=False)
    out = dev.parent / "eval/try_001"
    dummy.call(*cli, "parity", "--parity", table, "--out", out)
    print("late table", json.loads((out / "parity.json").read_text())["verdict"],
          "fixture preflight", dummy.ledger("can-submit", "flexref_v2", "validation").split()[:2])


def pairing(collector):
    """Test one worker's output checker and the reader at their handoff."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "flexref_v2/validation_002_fixture"
        pair = root / "dummy"
        step = pair / "run/3_flexref"
        step.mkdir(parents=True)
        selected = pair / "run/2_seletop"
        selected.mkdir()
        (root / "attempt.json").write_text("{}")
        (pair / "times.txt").write_text("start 1 gpu 0\nend 2 rc 0\n")
        (pair / "run/log").write_text("[gpu] synthetic")
        starts = [f"s{i}.pdb" for i in range(400)]
        (selected / "io.json").write_text(json.dumps({"output": starts}))
        (pair / "seeds_in.tsv").write_text("model\tseed\n" + "".join(
            f"{name}\t{i}\n" for i, name in enumerate(starts)))
        models = []
        for i, name in enumerate(starts):
            file = step / f"dummy_{i}.pdb"
            models.append(dict(file_name=file.name, ori_name=name, seed=i))
            label = starts[1 - i] if i < 2 else name
            file.write_text(f"REMARK initial structure 1 - {label}\n")
        (step / "io.json").write_text(json.dumps({"output": models}))
        outputs(root, {"dummy": {}}, {"devices": {"dummy": "0"}})
        observed = [collector.read_model(step / m["file_name"])[0]["start"] for m in models]
        print("worker checks returned, unique labels", len(set(observed)),
              "incorrect model identities", sum(a != b for a, b in zip(starts, observed)))


if __name__ == "__main__":
    minimization()
    integration()
    unmatched_endpoint()
    tests = Validation()
    try:
        tests.setUp()
        pairing(tests.c)
        gate_checks(tests)
    finally:
        tests.doCleanups()
