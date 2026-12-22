"""AI-written synthetic CPU tests. No reference models or job submission."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from t_velocity_batch_offline import bm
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


if __name__ == "__main__":
    unittest.main()
