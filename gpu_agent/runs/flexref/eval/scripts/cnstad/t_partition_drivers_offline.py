"""AI-written CPU checks for partition consumers using only dummy inputs."""
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from t_velocity_stage_offline import GPU, chain, parameters


def package(name, path):
    mod = ModuleType(name)
    mod.__path__ = [str(path)]
    return mod


# Load local GPU code without initializing a HADDOCK workflow.
MODULES = GPU.parents[2]
FX = "haddock.modules.refinement.flexref.gpu"
EM = "haddock.modules.refinement.emref.gpu"
RB = "haddock.modules.sampling.rigidbody.gpu"
with patch.dict(sys.modules, {
    FX: package(FX, GPU),
    EM: package(EM, MODULES / "refinement/emref/gpu"),
    RB: package(RB, MODULES / "sampling/rigidbody/gpu"),
}):
    from haddock.modules.refinement.flexref.gpu import batch_md, md, parity, velocity
    from haddock.modules.refinement.emref.gpu import engine as em_engine, protocol


def fixture(n=3, **overrides):
    ff, tree, x = chain()
    ff.top.atoms.segid = ["A"] * 4 + ["B"] * 4
    gt = parity.GPUTerms.__new__(parity.GPUTerms)
    gt.p = parameters(ambig_scale=1., mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0,
                      **overrides)
    gt.ff = ff
    gt.fft = Mock(nb=SimpleNamespace(roff=8.5))
    gt.air = Mock()
    gt.partition = velocity.RestraintPartition(gt.p, n)
    return gt, tree, x


class PartitionDrivers(unittest.TestCase):
    def test_flexref_single_model_receives_consistent_mask_and_stream(self):
        gt, tree, x = fixture()
        with patch.object(md.EM, "MDPotential"), \
                patch.object(md, "build_tree", return_value=(tree, None)), \
                patch.object(md, "run_stage", return_value=torch.from_numpy(x[None])) as stage:
            md.run_protocol(gt.ff, gt, gt.p, x, 3)
        stage.assert_called_once()
        np.testing.assert_array_equal(stage.call_args.args[2], [True, False, False])
        stream = stage.call_args.kwargs["stream"]
        self.assertAlmostEqual(stream._uniforms(1)[0], 0.141133844437342, delta=1e-15)

    def test_both_batch_drivers_use_model_order_and_independent_draws(self):
        gt, _, x = fixture()
        seeds = [3, 1, 3]
        coords = np.stack([x] * len(seeds))
        expected = [[True, False, False], [True, True, False], [True, False, False]]
        with patch.object(batch_md.BP, "BatchPotential") as potential, \
                patch.object(protocol.TT, "store5", return_value=np.zeros(len(x))):
            bf = batch_md.BatchFlexref(gt.ff, gt, gt.p, coords, seeds, [], device="cpu")
            np.testing.assert_array_equal(potential.call_args.args[3], expected)
            potential.reset_mock()
            protocol.BatchEmref(gt, gt.p, coords, seeds, [], device="cpu")
            potential.assert_called_once()
            np.testing.assert_array_equal(potential.call_args.args[3], expected)
        self.assertIsNot(bf.streams[0], bf.streams[2])
        observed = [stream._uniforms(1)[0] for stream in bf.streams]
        np.testing.assert_allclose(observed, [0.141133844437342, 0.458650118254611,
                                              0.141133844437342], rtol=0., atol=1e-15)

    def test_both_scoring_paths_replay_selection_without_moving_md_stream(self):
        gt, _, x = fixture()
        gt.torch, gt.dt, gt.dev = torch, torch.float64, torch.device("cpu")
        gt.seg = np.asarray(gt.ff.top.atoms.segid)
        zero = torch.zeros(1, dtype=gt.dt)
        gt.fft.bonded.return_value = dict.fromkeys(("bond", "angle", "impr", "dihe"), zero)
        gt.fft.pair_list.return_value = (torch.tensor([0]), torch.tensor([4]), None)
        gt.fft.nonbonded.return_value = (zero, zero)
        gt.air.energy.return_value = zero
        gt.surf, gt.chains, gt.w = Mock(), [], {}
        gt.surf.bsa_desolv.return_value = (zero, zero)
        _, stream = gt.partition.draw(3)
        gt.terms(x, 3)
        em_engine.emref_terms(gt, x, 3, surface=False)
        self.assertEqual(gt.air.energy.call_count, 2)
        for call in gt.air.energy.call_args_list:
            np.testing.assert_array_equal(call.args[1].numpy(), [[True, False, False]])
        self.assertAlmostEqual(stream._uniforms(1)[0], 0.141133844437342, delta=1e-15)
