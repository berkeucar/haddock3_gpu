"""AI-written CPU-only regressions for the native flexref velocity stream.

No structures, workflow, CNS process or campaign state needed. CNS numbers
below are from a synthetic chain of eight points. See VELOCITY_REFERENCE.md.
"""
from types import SimpleNamespace
import unittest

import numpy as np

from t_reassignment_offline import load


velocity = load("velocity")
Stream = velocity.VelocityStream
CHAIN = SimpleNamespace(group=np.repeat(np.arange(4), [3, 1, 1, 3]))


class VelocityDraws(unittest.TestCase):
    def test_pinned_cns_stage_sequence(self):
        # 3105ef38, five synthetic assignments, two partitions, two
        # singleton groups, hot tree retained for cool1, reset twice.
        expected = [
            (-3.32418803067640, 3.57106045774356, -3.59514507970053),
            (5.78626776663841, -3.80994835513603, 5.12772724432441),
            (1.20869367752243, 1.05739252034575, -0.18337369920031),
            (1.03814964637539, 2.57630369146268, 0.40060703713672),
        ]
        stream = Stream.for_model(12345, {}, 5)
        for i, bath in enumerate((2000, 1500, 1000, 500)):
            v = stream.cartesian(CHAIN, np.full(8, 100), bath, new_topology=i != 1)
            np.testing.assert_allclose(v[[0, 3, 7], [0, 1, 2]], expected[i],
                                       rtol=0., atol=1e-13)
        self.assertAlmostEqual(stream._uniforms(1)[0], 0.939008758795656, places=14)

    def test_cns_partition_consumption(self):
        # Observed offsets of the next random() after part, cv and the
        # fallback part=1. Seed 3 leaves one bin empty on its first pass.
        for seed, count, npart, draws in ((3, 0, 2, 0), (3, 1, 2, 12),
                                         (3, 2, 2, 2), (3, 3, 2, 6),
                                         (12345, 4, 3, 8), (12345, 8, 4, 32)):
            stream = Stream.for_model(seed, {"npart": npart}, count)
            self.assertEqual(stream.state, seed * pow(16807, draws, 2147483647) % 2147483647)
        self.assertEqual(Stream.for_model(3, {"randremoval": False}, 5).state, 3)
        self.assertEqual(Stream.for_model(3, {"randremoval": False}, 1).state, 3 * 16807)

    def test_retry_and_scoring_do_not_share_continuation(self):
        plan = velocity.RestraintPartition({"npart": 2}, 3)
        active, first = plan.draw(3)
        np.testing.assert_array_equal(active, [True, False, False])
        self.assertEqual(first.state, 3 * pow(16807, 6, 2147483647) % 2147483647)
        active[:] = False
        first._uniforms(20)
        plan.draw(12345)
        again, second = plan.draw(3)
        np.testing.assert_array_equal(again, [True, False, False])
        self.assertAlmostEqual(second._uniforms(1)[0], 0.141133844437342, delta=1e-15)

    def test_invalid_counts_are_rejected(self):
        for n, k in ((-1, 2), (1, 0), (3, -1)):
            with self.assertRaises(ValueError):
                velocity.RestraintPartition({"npart": k}, n)

    def test_scalar_order_mass_and_multiple_blocks(self):
        n = 1519
        tree = SimpleNamespace(group=np.zeros(n, int))
        masses = np.arange(1, n + 1)
        stream = Stream(32576)
        actual = stream.cartesian(tree, masses, 830, new_topology=True)
        state = 32576
        expected = np.empty_like(actual)
        for j in range(3):
            for i in range(n):
                z = 0.
                for _ in range(12):
                    state = (16807 * state) % 2147483647
                    z += state * 4.656612736467923e-10
                expected[i, j] = (z - 6.) * np.sqrt(.001987191 * 830 / masses[i]) * 20.45482949774598
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(stream.state, state)

    def test_seed_boundaries(self):
        for seed in (0, -7):
            np.testing.assert_allclose(Stream(seed)._uniforms(2),
                                       [0.461894005956444, 0.052789465372573],
                                       rtol=0, atol=1e-15)
        np.testing.assert_allclose(Stream(2147483647)._uniforms(2),
                                   [0., 0.461894005956444], rtol=0, atol=1e-15)

    def test_invalid_inputs_do_not_consume_draws(self):
        stream = Stream(17)
        for mass, bath in ((100, -1), (100, np.nan), (np.inf, 300), (0, 300)):
            with self.assertRaises(ValueError):
                stream.cartesian(CHAIN, np.full(8, mass), bath, new_topology=True)
            self.assertEqual(stream.state, 17)
