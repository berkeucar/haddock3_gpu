"""Offline investigation of the preparation write sequence. AI-written.

Run with gpu_agent/env/bin/python -IB. Only disposable synthetic metadata
is decoded. The frozen preparer runs with a private root and pair lookup.
"""
from contextlib import redirect_stdout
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


class Preparation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=GA / "runs/flexref_v2", prefix="offline-prep-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.original = self.root / "original"
        self.run_dir = self.root / "attempt/run"
        for step in prep.ARMS["flexref_short"]:
            (self.original / step).mkdir(parents=True)
            prep.save({"output": []}, self.original / step / "io.json")
        self.source = self.original / "02_seletop/io.json"
        self.target = self.run_dir / "02_seletop/io.json"
        self.seeds = self.run_dir.parent / "seeds_in.tsv"
        self.config = self.run_dir.parent / "arm.cfg"
        model = SimpleNamespace(file_name="dummy.dat", seed=73,
                                path=str(self.original / "01_rigidbody"))
        prep.save({"input": [model], "output": [model]}, self.source)
        self.before = self.source.read_bytes()
        (self.root / "docking.cfg").write_text('ambig_fname = "dummy.tbl"\n[flexref]\n')
        (self.root / "dummy.tbl").write_text("fixture\n")
        self.opens = []

    def prepare(self, deny=None):
        actual_open = Path.open

        def traced(path, mode="r", *args, **kwargs):
            if path == self.target and mode in ("r", "w"):
                self.opens.append(mode)
                if mode == "w" and self.opens.count("w") == deny:
                    raise PermissionError(errno.EACCES, "injected open failure", str(path))
            return actual_open(path, mode, *args, **kwargs)

        argv = [str(SOURCE), "--pair", "dummy", "--arm", "flexref_short",
                "--offset", "0", "--out", str(self.run_dir), "--nmodels", "1"]
        row = dict(haddock_run=self.original, work_dir=self.root)
        with patch.object(prep, "GA", self.root), patch.object(prep, "pair_row", return_value=row), \
                patch.object(sys, "argv", argv), patch.object(Path, "open", traced), \
                redirect_stdout(io.StringIO()):
            prep.main()

    def tearDown(self):
        self.assertEqual(self.source.read_bytes(), self.before)

    def test_zero_offset_two_writes_with_round_trip(self):
        self.prepare()
        self.assertEqual(self.opens, ["w", "r", "w"])
        data = prep.load(self.target)
        self.assertIs(data["input"][0], data["output"][0])
        self.assertEqual(data["output"][0].path, str(self.run_dir / "01_rigidbody"))
        self.assertEqual(self.seeds.read_text().splitlines()[-1], "dummy.dat\t73")
        self.assertTrue(self.config.is_file())

    def test_first_denial_leaves_copied_metadata(self):
        with self.assertRaises(PermissionError):
            self.prepare(deny=1)
        self.assertEqual(self.opens, ["w"])
        self.assertEqual(self.target.read_bytes(), self.before)
        self.assertFalse(self.seeds.exists())
        self.assertFalse(self.config.exists())

    def test_second_denial_leaves_repointed_metadata(self):
        with self.assertRaises(PermissionError) as error:
            self.prepare(deny=2)
        self.assertEqual(error.exception.errno, errno.EACCES)
        self.assertEqual(self.opens, ["w", "r", "w"])
        self.assertEqual(prep.load(self.target)["output"][0].path,
                         str(self.run_dir / "01_rigidbody"))
        self.assertFalse(self.seeds.exists())
        self.assertFalse(self.config.exists())
        with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
            self.prepare()

    @unittest.skipIf(os.geteuid() == 0, "requires ordinary file permissions")
    def test_read_only_source_mode_blocks_first_write(self):
        # Change the mode of a newly created private synthetic file only.
        self.source.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        with self.assertRaises(PermissionError):
            self.prepare()
        self.assertEqual(self.opens, ["w"])
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o444)
        self.assertFalse(self.seeds.exists())
        self.assertFalse(self.config.exists())


if __name__ == "__main__":
    unittest.main()
