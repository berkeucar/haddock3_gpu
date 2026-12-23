"""AI-written offline checks for the shared frozen preparer.

Execute using unittest discovery on a host with the campaign filesystem.
Only synthetic inputs in a new private directory are read by the preparer.
No controller, campaign records, reference data, validation or job launch.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import errno
from importlib.util import module_from_spec, spec_from_file_location
import io
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

GA = Path(__file__).resolve().parents[4]
SOURCE = GA / "runs/stage0_baseline/eval/scripts/prep_arm.py"
spec = spec_from_file_location("fixture_preparation", SOURCE)
prep = module_from_spec(spec)
spec.loader.exec_module(prep)


def encode(data):
    return prep.jsonpickle.encode(data, indent=4, keys=False)


def snapshot(root):
    return {p.relative_to(root): (p.stat().st_mode, p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*") if p.is_file()}


class Preparation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=GA / "runs/flexref_v2", prefix="offline-prep-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "reference"
        self.original = self.work / "original"
        self.destinations("attempt")
        self.row = dict(haddock_run=self.original, work_dir=self.work)
        self.source = self.original / "02_seletop/io.json"
        for arm in ("flexref_short", "emref_only"):
            for step in prep.ARMS[arm]:
                directory = self.original / step
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "io.json").write_text(encode({"output": []}))
                (directory / "params.cfg").write_text("unchanged\n")
        (self.work / "docking.cfg").write_text(
            'ambig_fname = "dummy.tbl"\n[flexref]\nK = 1\n[emref]\nK = 2\n[other]\n')
        (self.work / "dummy.tbl").write_text("fixture\n")
        self.populate("01_rigidbody", "02_seletop", "rigidbody")
        self.populate("03_flexref", "04_seletop", "flexref")
        self.enter_patch(patch.object(prep, "GA", self.root))
        self.enter_patch(redirect_stdout(io.StringIO()))
        self.errors = io.StringIO()
        self.enter_patch(redirect_stderr(self.errors))

    def destinations(self, attempt):
        self.run_dir = self.root / attempt / "run"
        self.target = self.run_dir / "02_seletop/io.json"
        self.seeds = self.run_dir.parent / "seeds_in.tsv"
        self.config = self.run_dir.parent / "arm.cfg"
        self.table = self.run_dir.parent / "dummy.tbl"

    def enter_patch(self, manager):
        manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)

    def populate(self, upstream, selection, prefix):
        base = self.original / upstream
        data = self.original / "data" / upstream
        data.mkdir(parents=True)
        (data / "r.tbl").write_text("restraint\n")
        models = []
        for n, seed in enumerate(("073", 95, 311), 1):
            name = f"{prefix}_{n}.pdb"
            (base / (name + (".gz" if n == 1 else ""))).write_bytes(b"fixture")
            models.append(SimpleNamespace(
                file_name=name, seed=seed, path=str(base), full_name=str(base / name),
                rel_path=Path("..", upstream, name), restr_fname=f"../data/{upstream}/r.tbl"))
        (base / "io.json").write_text(encode({"output": models}))
        (self.original / selection / "io.json").write_text(
            encode({"input": models, "output": [models[1], models[0]]}))

    def args(self, **options):
        defaults = dict(pair="dummy", arm="flexref_short", out=self.run_dir,
                        offset=0, nmodels=2, ncores=4)
        return SimpleNamespace(**{**defaults, **options})

    def prepare(self, **options):
        before = snapshot(self.work)
        try:
            prep.prepare(self.args(**options), self.row)
        finally:
            self.assertEqual(snapshot(self.work), before)

    def assert_unpublished(self, *, competitor=None):
        for file in (self.config, self.seeds, self.table, self.target):
            if file != competitor:
                self.assertFalse(os.path.lexists(file), file)
        self.assertFalse(list(self.run_dir.parent.rglob(".*")))
        self.assertEqual(list(self.run_dir.rglob("io.json")),
                         [] if competitor != self.target else [self.target])

    def test_cli_read_only_sources_no_copied_metadata_no_reopen(self):
        for file in self.original.glob("*/io.json"):
            file.chmod(0o444)
        before = snapshot(self.work)
        argv = [str(SOURCE), "--pair", "dummy", "--arm", "flexref_short",
                "--offset", "0", "--out", str(self.run_dir), "--nmodels", "2"]
        with patch.object(sys, "argv", argv), patch.object(prep, "pair_row", return_value=self.row), \
                patch.object(prep.shutil, "copy2", wraps=prep.shutil.copy2) as copied, \
                patch.object(prep.os, "link", wraps=os.link) as linked:
            prep.main()
        self.assertEqual(before, snapshot(self.work))
        self.assertFalse(any(c.args[0].name == "io.json" for c in copied.call_args_list))
        links = [c.args for c in linked.call_args_list if c.args[1].name == "io.json"]
        self.assertEqual(len(links), 3)
        self.assertEqual(sum(dest == self.target for _, dest in links), 1)
        for tmp, dest in links:
            self.assertEqual(tmp.parent, dest.parent)
            self.assertFalse(tmp.exists())
            self.assertEqual(dest.stat().st_nlink, 1)
            self.assertEqual(dest.stat().st_uid, os.geteuid())
            self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o600)
        self.assertTrue(self.config.read_text().endswith("[flexref]\nK = 1\ndebug = true\n"))
        self.assertEqual(self.seeds.read_text(), "model\tseed\nrigidbody_2.pdb\t95\nrigidbody_1.pdb\t73\n")
        sel = prep.load(self.target)
        self.assertIs(sel["output"][1], sel["input"][0])
        self.assertIs(type(sel["input"][0].seed), int)
        self.assertEqual(sel["input"][2].seed, 311)
        self.assertEqual(self.table.read_text(), "fixture\n")

    def test_all_arms_match_legacy_round_trip_for_selection(self):
        for arm, upstream, step in (("flexref_short", "01_rigidbody", "02_seletop"),
                                    ("flexref_end", "01_rigidbody", "02_seletop"),
                                    ("emref_only", "03_flexref", "04_seletop")):
            out = self.root / arm / "run"
            self.prepare(arm=arm, out=out, offset=17, nmodels=1)
            expected = prep.load(self.original / step / "io.json")
            if arm == "flexref_short":
                expected["output"] = expected["output"][:1]
            prep.Repointer(self.original, out, prep.ARMS[arm]).walk(expected)
            # Old code serialized once before reseeding and a second time afterwards.
            expected = prep.jsonpickle.decode(encode(expected), keys=False)
            for m in expected["output"]:
                m.seed = int(m.seed) + 17
            self.assertEqual((out / "02_seletop/io.json").read_text(), encode(expected))
            actual = prep.load(out / "02_seletop/io.json")
            self.assertIs(actual["input"][1], actual["output"][0])
            self.assertEqual(actual["input"][1].seed, 112)
            new = prep.ARMS[arm][upstream]
            model = actual["output"][0]
            self.assertEqual(model.path, str(out / new))
            self.assertEqual(model.full_name, str(out / new / model.file_name))
            self.assertEqual(model.rel_path, Path("..", new, model.file_name))
            self.assertEqual(model.restr_fname, f"../data/{new}/r.tbl")
            self.assertEqual((out / "data" / new / "r.tbl").read_text(), "restraint\n")
            self.assertEqual((out / new / "params.cfg").read_text(), "unchanged\n")
            self.assertEqual(prep.load(out / new / "io.json")["output"][1].seed, 95)
            cfg = (out.parent / "arm.cfg").read_text()
            self.assertEqual("[other]" in cfg, arm == "flexref_end")
            self.assertEqual("[flexref]" in cfg, arm != "emref_only")
            self.assertEqual("[emref]" in cfg, arm != "flexref_short")
            self.assertEqual("debug = true" in cfg, arm == "flexref_short")
            if arm == "flexref_short":
                self.assertFalse((out / new / "rigidbody_1.pdb.gz").exists())
            if arm == "emref_only":
                self.assertTrue((out / new / "flexref_3.pdb").is_file())

    def test_haddock_objects_share_topology_and_keep_input_order(self):
        from haddock.libs.libontology import PDBFile, TopologyFile

        base = self.original / "01_rigidbody"
        topology = TopologyFile("dummy.psf", path=self.original / "00_topoaa")
        (self.original / "00_topoaa/dummy.psf").write_bytes(b"fixture")
        models = [PDBFile(f"rigidbody_{i}.pdb", path=base, topology=topology)
                  for i in (1, 2, 3)]
        for i, model in enumerate(models):
            model.seed = 900 + i
            model.full_name = model.file_name
        self.source.write_text(encode({"input": models, "output": [models[2], models[0]]}))
        self.prepare(offset=17)
        saved = prep.load(self.target)
        self.assertEqual([m.seed for m in saved["input"]], [917, 901, 919])
        self.assertIs(saved["output"][0], saved["input"][2])
        self.assertIs(saved["output"][0].topology, saved["output"][1].topology)
        self.assertEqual(saved["input"][0].topology.path, str(self.run_dir / "00_topoaa"))
        self.assertEqual(saved["input"][0].full_name, "rigidbody_1.pdb")

    def test_missing_ambiguous_or_duplicate_models_and_invalid_seed(self):
        with self.assertRaisesRegex(ValueError, "count"):
            self.prepare(nmodels=3)
        with self.assertRaisesRegex(ValueError, "count"):
            self.prepare(nmodels=0)
        original = self.source.read_text()
        for kind in ("duplicate", "seed", "path"):
            sel = prep.jsonpickle.decode(original, keys=False)
            if kind == "duplicate":
                sel["output"][1] = sel["output"][0]
            elif kind == "seed":
                sel["output"][1].seed = None
            else:
                sel["output"][1].path = str(self.root)
            self.source.write_text(encode(sel))
            with self.assertRaisesRegex(ValueError, kind):
                self.prepare()
            self.assert_unpublished()
        self.source.write_text(original)
        upstream = self.original / "01_rigidbody"
        (upstream / "rigidbody_1.pdb").touch()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.prepare()
        self.assert_unpublished()
        (upstream / "rigidbody_2.pdb").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.prepare(out=self.root / "missing/run", nmodels=1)
        self.assertFalse((self.root / "missing/arm.cfg").exists())

    def test_denied_creation_reports_filesystem_context(self):
        create = prep.NamedTemporaryFile

        def denied(**kwargs):
            if kwargs["dir"] == self.target.parent:
                raise PermissionError(errno.EACCES, "injected")
            return create(**kwargs)

        with patch.object(prep, "NamedTemporaryFile", denied), self.assertRaises(PermissionError):
            self.prepare()
        for token in ("operation=create", "errno=13", "uid=", "gid=", "mode=", "host=",
                      str(self.target.parent)):
            self.assertIn(token, self.errors.getvalue())
        self.assert_unpublished()
        with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
            self.prepare()

    def test_unwritable_attempt_does_not_publish(self):
        with patch.object(Path, "mkdir", side_effect=PermissionError(errno.EACCES, "denied")), \
                self.assertRaises(PermissionError):
            self.prepare()
        self.assertIn("operation=mkdir errno=13", self.errors.getvalue())
        self.assert_unpublished()

    def test_ambiguous_pair_index_is_rejected(self):
        (self.root / "panels").mkdir()
        index = self.root / "panels/pair_index.csv"
        index.write_text("pair\ndummy\ndummy\n")
        for name in ("absent", "dummy"):
            with self.assertRaisesRegex(SystemExit, "exactly one"):
                prep.pair_row(name)
        self.assert_unpublished()

    def test_denied_publication_and_late_failure_roll_back_only_our_links(self):
        link = os.link
        for name in ("io.json", "arm.cfg"):
            def denied(src, dest):
                if dest in (self.target, self.config) and dest.name == name:
                    raise PermissionError(errno.EACCES, "injected")
                return link(src, dest)

            self.destinations(name)
            with patch.object(prep.os, "link", denied), self.assertRaises(PermissionError):
                self.prepare()
            self.assertIn("operation=publish errno=13", self.errors.getvalue())
            self.assertIn("temporary=", self.errors.getvalue())
            self.assert_unpublished()

    def test_interruption_during_sync(self):
        with patch.object(prep.os, "fsync", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.prepare()
        self.assert_unpublished()

    def test_interrupted_short_write_leaves_no_published_metadata(self):
        create = prep.NamedTemporaryFile

        def failing_file(**kwargs):
            temp = create(**kwargs)
            if kwargs["dir"] == self.target.parent:
                write = temp.write

                def interrupted(payload):
                    write(payload[:5])
                    raise OSError(errno.ENOSPC, "injected")

                temp.write = interrupted
            return temp

        with patch.object(prep, "NamedTemporaryFile", failing_file), self.assertRaises(
                OSError) as exc:
            self.prepare()
        self.assertEqual(exc.exception.errno, errno.ENOSPC)
        self.assertIn("operation=write", self.errors.getvalue())
        self.assert_unpublished()

    def test_corrupt_readback_is_not_published(self):
        read = Path.read_bytes

        def corrupt(path):
            if path.parent == self.target.parent and path.name.startswith(".io.json."):
                return b"truncated"
            return read(path)

        with patch.object(Path, "read_bytes", corrupt), self.assertRaisesRegex(ValueError, "readback"):
            self.prepare()
        self.assert_unpublished()

    def test_loss_of_shared_object_on_decode_is_rejected(self):
        decode = prep.jsonpickle.decode

        def detach(data, **kwargs):
            result = decode(data, **kwargs)
            if str(self.run_dir) in data and "input" in result:
                result["output"][0] = SimpleNamespace(**vars(result["output"][0]))
            return result

        with patch.object(prep.jsonpickle, "decode", detach), self.assertRaisesRegex(
                ValueError, "references"):
            self.prepare()
        self.assert_unpublished()

    def test_existing_destinations_and_linked_parent(self):
        self.run_dir.parent.mkdir()
        for file in (self.seeds, self.config, self.table):
            file.write_text("earlier attempt")
            with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
                self.prepare()
            self.assertEqual(file.read_text(), "earlier attempt")
            file.unlink()
        self.run_dir.mkdir()
        with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
            self.prepare()
        (self.root / "alias").symlink_to(self.run_dir.parent)
        for out in (self.root / "alias/run2", self.original / "new", self.work / "new"):
            with self.assertRaisesRegex(SystemExit, "private output"):
                self.prepare(out=out)
            self.assertFalse(out.exists())

    def test_same_name_arrives_during_publication(self):
        link = os.link

        def competing(src, dest):
            if dest == self.target:
                dest.write_text("competing writer")
            return link(src, dest)

        with patch.object(prep.os, "link", competing), self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(self.target.read_text(), "competing writer")
        self.assert_unpublished(competitor=self.target)

    def test_concurrent_preparations_on_campaign_filesystem(self):
        before = snapshot(self.work)
        with ThreadPoolExecutor(max_workers=4) as pool:
            calls = []
            for i in range(8):
                args = self.args(out=self.root / f"lane{i}/run", offset=i)
                calls.append(pool.submit(prep.prepare, args, self.row))
            for future in calls:
                future.result()
        self.assertEqual(snapshot(self.work), before)
        for i in range(8):
            run = self.root / f"lane{i}/run"
            model = prep.load(run / "02_seletop/io.json")["output"][0]
            self.assertEqual(model.seed, 95 + i)
            self.assertEqual(model.path, str(run / "01_rigidbody"))
            self.assertTrue((run.parent / "arm.cfg").is_file())
            self.assertFalse(list(run.parent.rglob(".*")))


if __name__ == "__main__":
    unittest.main()
