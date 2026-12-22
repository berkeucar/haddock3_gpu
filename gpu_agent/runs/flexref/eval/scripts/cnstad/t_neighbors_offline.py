"""AI-written synthetic CPU tests. No reference models or job submission."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from t_velocity_batch_offline import batch, bm, chain, md, parameters
from t_reassignment_offline import GPU

SCRIPTS = GPU.parents[5] / "gpu_agent/runs/flexref_v2/eval/scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import neighbor_probe as probe


def fixture():
    # Exercise the actual builder, exclusions and padded static storage.
    p = bm.BP.BatchPotential.__new__(bm.BP.BatchPotential)
    p.dev, p.pdt, p.N = torch.device("cpu"), torch.float32, 3
    p.compact_pairs = p.sym_lists = p._use_triton = False
    p.excl, p.k14, p.segi = torch.tensor([1]), torch.tensor([2]), torch.tensor([0, 0, 1])
    p.roff2, p.cutnb2 = 8.5**2, 10.5**2
    group = torch.tensor([[0, 0, 1], [0, 0, 1]])
    x = torch.zeros((2, 3, 3), dtype=torch.float64)
    x[:, 2, 0] = 10.51
    x[:, 1, 0] = 5.0
    pairs, _ = p.to_static(p.build_pairs(x, "tad", group), None)
    return p, group, x, pairs


class ProbeTests(unittest.TestCase):
    def test_symmetric_lists_count_both_directions(self):
        p, group, x, _ = fixture()
        p.sym_lists = p._use_triton = True
        old = p.build_pairs(x, "tad", group)
        x[1, 2, 0] = 8.49
        fresh = p.build_pairs(x, "tad", group)
        def keys(pairs):
            row = pairs["b"] == 1
            one = {k: pairs[k][row] for k in ("i", "j", "is14", "intra")}
            return probe.active_keys(x[1:], dict(one, sym=True), p.roff2, p.pdt)
        self.assertEqual(probe.missing(keys(fresh), keys(old)), 2)
        self.assertEqual(probe.missing(keys(old), keys(fresh)), 0)

    def test_hidden_excursion_and_translation(self):
        p, group, x, pairs = fixture()

        def force(pos, record, scale, energy):
            keys = probe.active_keys(pos, record, p.roff2, p.pdt)
            return None, torch.full_like(pos, len(keys))

        p.nonbonded = force
        batch = SimpleNamespace(X=x, pot=p, valid_tol=1.)
        observer = probe.ForceProbe(batch, "test", group)
        for slot in range(3):
            positions = x.clone()
            if slot == 1:
                positions[1, 2, 0] = 8.49  # only k2/k3, returns before k4
            if slot == 2:
                positions[1] += 2.  # rigid translation, no change in active pairs
            observer.position(positions)
        observer.inspect(pairs, 1.)
        events = [e for e in observer.events if e["row"] == 1]
        self.assertEqual([(e["site"], e["missing"], e["force_delta"]) for e in events],
                         [(2, 1, 1.), (4, 0, 0.)])
        with self.assertRaises(FloatingPointError):
            observer.inspect(pairs, 1.)  # a missing replay cannot reuse old positions


class CoverageTests(unittest.TestCase):
    def test_candidate_search_ignores_large_global_translations(self):
        p, group, x, _ = fixture()
        x[:, 0, 0], x[:, 2, 0] = 3.9, 12.1
        # Rounding before subtraction changes 8.2 to 16 at 2**26.
        for compact in (False, True):
            p.compact_pairs = compact
            for offset in (0., 2.**26, -2.**26):
                coords = x + offset
                result = p.build_pairs(coords, "tad", group)
                self.assertEqual(result["n"], 4)
                self.assertEqual(int(result["is14"].sum()), 2)
                torch.testing.assert_close(result["X0"], coords)

    def test_far_apart_groups_keep_local_neighbors(self):
        p, _, _, _ = fixture()
        p.N = 32  # cdist normally switches to matrix multiplication here
        p.segi = torch.zeros(p.N, dtype=torch.long)
        group = torch.zeros((1, p.N), dtype=torch.long)
        group[0, -1] = 1
        x = torch.zeros((1, p.N, 3), dtype=torch.float64)
        for offset in (2.**16, 2.**30):
            x[0, -2, 0], x[0, -1, 0] = offset + 3.9, offset + 12.1
            result = p.build_pairs(x, "tad", group)
            self.assertEqual(result["n"], 1)
            self.assertEqual({int(result["i"][0]), int(result["j"][0])}, {30, 31})

    def test_scalar_stage_rebuilds_before_transient_force(self):
        ff, tree, x = chain()
        system = md.TAD.TADSystem(tree, ff.top.atoms.mass)
        stage = md.SCH.build_schedule(parameters(tadfactor=1, mdsteps_rigid=2))[0]
        start = torch.from_numpy(x[None])
        calls, distances, builds = [], [], []

        def pairs_for(pos):
            builds.append(pos.clone())
            return builds[-1], None

        def energy(pos, ref, *args):
            distances.append(float((pos.detach()[0] - ref).abs().max()))
            return pos * 0.

        def step(system, state, h, force, **kwargs):
            shifts = (0., 0., 0.) if not calls else (0.5, 0.51, 0.)
            calls.append(shifts)
            for shift in shifts:
                pos = torch.zeros_like(start)
                pos[0, 0, 0] = shift
                force(pos)

        pot = SimpleNamespace(pairs_for=pairs_for, energy=energy)
        with patch.object(md.TAD, "rkn4_step", side_effect=step):
            md.run_stage(system, pot, [], start, stage.t_init, stage.cycles, 0.,
                         stream=md.VelocityStream(12345), bonds=ff.top.bonds)
        self.assertEqual(distances, [0., 0., 0., .5, 0., 0.])
        self.assertEqual([float(b[0, 0]) for b in builds], [0., 0., 0., .51, 0.])

    def test_missing_or_nonfinite_slot_and_refresh(self):
        x = torch.zeros(2, 3, 3, dtype=torch.float64)
        guard = bm._ForceCoverage(x)
        guard.reference.copy_(x)
        ptr = guard.reference.data_ptr()
        for shift in (0., 15.):
            guard.reference.copy_(x + shift)
            self.assertEqual(guard.reference.data_ptr(), ptr)
            guard.begin()
            for distance in (0., 0.5, 0.25):
                y = x + shift
                y[1, 1, 2] += distance
                guard.measure(y)
            self.assertEqual(guard.peak(), .5)
        for value in (None, float("nan"), float("inf")):
            guard.begin()
            guard.measure(x)
            guard.measure(x)
            if value is not None:
                guard.measure(x + value)
            with self.assertRaises(FloatingPointError):
                guard.peak()

    def test_intermediate_excursions_redo_from_original_state(self):
        for site in (1, 2):  # k2/k3 or k4
            for graphs, grow in ((False, False), (True, False), (True, True)):
                with self.subTest(site=site, graphs=graphs, growth=grow):
                    self.exercise_site(site, graphs, grow)

    def exercise_site(self, site, graphs, grow):
        ff, tree, x = chain()
        params = parameters(mdsteps_rigid=3, mdsteps_cool1=0, mdsteps_cool2=0,
                            mdsteps_cool3=0)
        bf = batch(ff, params, x[None], [20])
        bf.graphs = graphs
        builds, calls, distances = [], [], []
        def build(x, *args, **kwargs):
            builds.append(x.clone())
            return dict(n=1, X0=x.clone())
        def evaluate(x, pairs, *args, **kwargs):
            distances.append(float((x - pairs["X0"]).abs().max()))
            return None, torch.zeros_like(x)
        bf.pot.build_pairs = build
        bf.pot.to_static = lambda new, old: (new, grow and old is not None)
        bf.pot.energy_forces = evaluate

        def step(system, state, h, force, **kwargs):
            calls.append([t.clone() for t in state.y + state.yd])
            for i in range(3):
                first_step = len(calls) <= (2 if graphs else 1)
                pos = builds[0 if first_step else -1].clone()
                if first_step and i == site:
                    pos[0, 0, 0] += 2.1
                force(pos)
            # Both position and velocity change. Discarding only one breaks
            # the next step, as does accidentally applying a proposal twice.
            state.y[1].add_(1.)
            state.yd[1].add_(2.)
            return pos, None, pos.new_ones(1)
        def capture(sysb, state, h, force, gamma, bath):
            return SimpleNamespace(step=lambda: step(sysb, state, h, force))

        with patch.object(md, "build_tree", return_value=(tree, None)), \
                patch.object(bm, "GraphStepper", side_effect=capture), \
                patch.object(bm, "rkn4_step", side_effect=step), \
                patch.object(md, "stage_state", wraps=md.stage_state) as setup:
            final, _ = bf.run()
            setup.assert_called_once()
        torch.testing.assert_close(final, torch.from_numpy(x[None]) + 3.)
        self.assertEqual(bf.stats["tad_force_sites"], 9)
        self.assertEqual(bf.stats["force_evals"], 9)
        self.assertEqual(bf.stats["discarded_steps"], int(graphs))
        self.assertEqual(bf.stats["over_skin_trials"], int(graphs))
        self.assertEqual(bf.stats.get("graph_captures", 0), (2 if grow else 1) if graphs else 0)
        self.assertLessEqual(bf.stats["max_accepted_disp"], .5)
        self.assertEqual(len(calls), 4 if graphs else 3)
        for index, call in enumerate(calls):
            step_index = max(0, index - int(graphs))
            for k, (before, now) in enumerate(zip(calls[0], call)):
                increment = {1: 1., 4: 2.}.get(k, 0.)
                torch.testing.assert_close(now, before + step_index * increment)
            if not graphs or index:
                self.assertLessEqual(max(distances[index * 3:index * 3 + 3]), .5)


if __name__ == "__main__":
    unittest.main()
