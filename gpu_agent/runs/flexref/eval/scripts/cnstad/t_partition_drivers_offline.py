"""AI-written CPU checks for partition consumers using only dummy inputs."""
from contextlib import ExitStack
import os
from pathlib import Path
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
    from haddock.modules.refinement.flexref.gpu import batch_md, energy, md, parity, surface, velocity
    from haddock.modules.refinement.flexref.gpu import engine as fx_engine
    from haddock.modules.refinement.emref.gpu import engine as em_engine, protocol
    from haddock.modules.sampling.rigidbody.gpu import cnsio, engine as rb_engine
    LOCAL = {k: v for k, v in sys.modules.items() if k.startswith((FX, EM, RB))}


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


class PartitionReports(unittest.TestCase):
    def test_effective_number_and_working_and_test_statistics(self):
        def rms(values):
            return np.sqrt(np.mean(np.square(values))) if values else 0.

        air = SimpleNamespace(up=torch.zeros(3), lo=torch.zeros(3),
                              distances=lambda x: torch.tensor([[1., 2., 3.]]))
        for overrides, number, test in (({}, 2, [2., 3.]), ({"npart": 3}, 3, [3.]),
                                        ({"npart": 1}, 1, [1., 2., 3.]),
                                        ({"npart": 4}, 0, []), ({"randremoval": False}, 0, [])):
            gt, _, _ = fixture(**overrides)
            self.assertEqual(gt.partition.reported_npart, number)
            report, = fx_engine.air_report(air, torch.zeros(1), gt.active(3)[None])
            work = [x for x in (1., 2., 3.) if x not in test]
            np.testing.assert_allclose(report, [rms(work), len(work), rms(test), len(test)])

    def test_empty_class_has_no_members_or_test_statistics(self):
        with patch.dict(sys.modules, LOCAL), patch.object(Path, "read_text", return_value="! empty"):
            with self.assertWarnsRegex(UserWarning, "cross-validation disabled"):
                records = parity._read_ambiguous("dummy.tbl", None)
        air = energy.AIR(records)
        gt, _, _ = fixture(n=0)
        self.assertEqual(gt.partition.reported_npart, 0)
        masks = np.stack([gt.active(3), gt.active(5)])
        x = torch.zeros(2, 4, 3, dtype=torch.float64)
        self.assertEqual(fx_engine.air_report(air, x, masks), [(0., 0, 0., 0)] * 2)
        self.assertEqual(air.energy(x, torch.from_numpy(masks), 1.).tolist(), [0., 0.])
        batched = batch_md.BP.BatchAIR(air, masks, x.device, x.dtype, x.dtype)
        energies, forces = batched.energy_forces(x, None)
        self.assertEqual(energies.tolist(), [0., 0.])
        self.assertIsNone(forces)

    def test_malformed_input_cannot_silently_disable_removal(self):
        with patch.dict(sys.modules, LOCAL), patch.object(Path, "read_text", return_value="invalid"):
            with self.assertRaisesRegex(ValueError, "no recognized assignments"):
                parity._read_ambiguous("dummy.tbl", None)

    def header(self, engine, n, remove, *, worker=False):
        """Exercise actual header routing, mocking all dynamics and file I/O."""
        gt, _, x = fixture(n=n, randremoval=remove)
        gt.seg, gt.air.K = gt.ff.top.atoms.segid, n
        gt.fft.nb.elec_mode = "cdie_shift"
        gt.surf = SimpleNamespace(dev="cpu", dt=torch.float64, rad=torch.ones(1),
                                  asp=torch.ones(1), accu=0.)
        gt.chains = []
        gt.w = dict.fromkeys(("vdw", "elec", "air", "bsa", "desolv"), 1.)
        params = dict(gpu_device="cpu", npart=2, randremoval=remove, ncores=1)
        params.update({"w_" + key: value for key, value in gt.w.items()})
        module = SimpleNamespace(name="dummy", params=params, log=Mock())
        model = SimpleNamespace(seed=3, path=".", file_name="dummy",
                                topology=SimpleNamespace(path=".", file_name="table"))
        # Nonzero sentinel values must be cleared on a disabled test set.
        g = dict.fromkeys((*gt.w, "bonds", "angles", "improper", "dihe"), 0.)
        report = dict(g=g, rms4=(0.,) * 4, air=(1., 1, 2.5, 3), eint=(0., 0.),
                      cd=(0., 0., 0), total=0.)
        libcns = SimpleNamespace(prepare_expected_pdb=Mock(return_value=SimpleNamespace()))
        with ExitStack() as ctx:
            ctx.enter_context(patch.dict(sys.modules, {**LOCAL, "haddock.libs.libcns": libcns}))
            ctx.enter_context(patch.dict(os.environ, {"H3GPU_EM_WORKERS": "1" if worker else "0"}))
            ctx.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
            ctx.enter_context(patch.object(Path, "mkdir"))
            ctx.enter_context(patch.object(rb_engine, "_plain", return_value="dummy"))
            ctx.enter_context(patch.object(cnsio, "read_pdb_coords", return_value=x))
            ctx.enter_context(patch.object(parity, "GPUTerms", return_value=gt))
            ctx.enter_context(patch.object(engine, "read_template"))
            write = ctx.enter_context(patch.object(engine, "write_pdb"))
            if engine is fx_engine:
                batch = ctx.enter_context(patch.object(batch_md, "BatchFlexref"))
                batch.return_value.run.return_value = torch.from_numpy(x[None]), dict(stats={}, timing={})
                ctx.enter_context(patch.object(engine, "finish_batch", return_value=[report]))
                engine.run_flexref_gpu(module, [model], 1, ["dummy"])
            else:
                if worker:
                    # Exercise the worker initializer and task in-process.
                    def pool(*args, initializer, initargs):
                        initializer(*initargs)
                        result = Mock()
                        result.apply_async.side_effect = lambda fn, args: SimpleNamespace(
                            get=lambda: fn(*args))
                        return result

                    ctx.enter_context(patch.dict(engine._W))
                    ctx.enter_context(patch.object(torch, "set_num_threads"))
                    ctx.enter_context(patch("multiprocessing.get_context",
                                            return_value=SimpleNamespace(Pool=pool)))
                batch = ctx.enter_context(patch.object(protocol, "BatchEmref"))
                batch.return_value.run.return_value = torch.from_numpy(x[None])
                ctx.enter_context(patch.object(engine, "_finish_batch", return_value=[report]))
                ctx.enter_context(patch.object(surface, "bsa_desolv", return_value=(0., 0.)))
                engine.run_emref_gpu(module, [model], ["dummy"])
            write.assert_called_once()
            return write.call_args.args[1]

    def test_actual_flexref_and_emref_headers(self):
        for engine, worker in ((fx_engine, False), (em_engine, False), (em_engine, True)):
            for n, remove, expected in ((3, True, "2, 3, 2.5"), (1, True, "0, 0, 0"),
                                        (3, False, "0, 0, 0"), (0, True, "0, 0, 0")):
                with self.subTest(engine=engine.__name__, worker=worker, n=n, remove=remove):
                    header = self.header(engine, n, remove, worker=worker)
                    self.assertIn("REMARK AIRs cross-validation: " + expected, header)
                    self.assertIn("REMARK violations.: 1, 0, 0, 0, 0, 0, 0", header)
