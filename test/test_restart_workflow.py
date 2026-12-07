"""Prepare/stage synthetic checkpoints without initializing or running JAX."""

import json
from pathlib import Path
import tempfile
import unittest

import netCDF4 as nc

from configuration.scripts.tests.compare_case import ROOT, read_namelist
from configuration.scripts.tests.restart_test import checkpoint, prepare, stage


class RestartWorkflowTest(unittest.TestCase):
    def setUp(self):
        # Keep generated relative source paths on the source drive on Windows.
        temporary = tempfile.TemporaryDirectory(prefix="restart_workflow_", dir=ROOT / "cases")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "experiment"
        prepare(self.output)

    def write_checkpoint(self, case="first_half", step=120, day=6, histrest=True):
        folder = self.output / case / "restart"
        with nc.Dataset(folder / f"iced.2005-01-{day:02d}-00000.nc", "w") as ds:
            ds.setncatts(dict(myear=2005, mmonth=1, mday=day, msec=0, istep1=step))
            ds.createDimension("ni", 2)
            ds.createDimension("nj", 2)
            ds.createVariable("aicen", "f8", ("nj", "ni"))[:] = 0.5
        if histrest:
            with nc.Dataset(folder / f"iceh_rd.2005-01-{day:02d}-00000.nc", "w") as ds:
                for name in ("time_beg", "avgct", "albcnt1", "snwcnt1"):
                    ds.createVariable(name, "f8")[...] = 0.0

    def test_isolated_cases_and_relative_source(self):
        for name, steps in (("continuous", "240"), ("first_half", "120"), ("resumed", "120")):
            case = self.output / name
            entries = read_namelist(case / "ice_in")
            self.assertEqual(entries["npt"], steps)
            metadata = json.loads((case / "case.json").read_text())
            self.assertFalse(Path(metadata["source"]).is_absolute())
            self.assertEqual((case / metadata["source"]).resolve(), ROOT)
            self.assertFalse(list((case / "history").iterdir()))
        self.assertFalse((self.output / "resumed/ice.restart_file").exists())
        self.assertIn("sbatch", (self.output / "README.md").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            prepare(self.output)

    def test_stage_copies_core_and_history_and_refuses_repeat(self):
        self.write_checkpoint()
        pointer = stage(self.output)
        self.assertEqual(pointer.read_text().strip(), "./restart/iced.2005-01-06-00000.nc")
        self.assertTrue((self.output / "resumed/restart/iceh_rd.2005-01-06-00000.nc").is_file())
        with self.assertRaises(FileExistsError):
            stage(self.output)

    def test_missing_accumulator_does_not_write_pointer(self):
        self.write_checkpoint(histrest=False)
        with self.assertRaisesRegex(ValueError, "no completed daily"):
            stage(self.output)
        self.assertFalse((self.output / "resumed/ice.restart_file").exists())
        self.assertFalse(list((self.output / "resumed/restart").iterdir()))

    def test_empty_daily_accumulator_needs_completed_history_interval(self):
        self.write_checkpoint(histrest=False)
        with nc.Dataset(self.output / "first_half/history/iceh.2005-01-05.nc", "w") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("nbnd", 2)
            time = ds.createVariable("time", "f8", ("time",))
            time.units = "days since 2005-01-01"
            time.calendar = "360_day"
            time.bounds = "time_bounds"
            time[:] = 5
            ds.createVariable("time_bounds", "f8", ("time", "nbnd"))[:] = [[4, 5]]
        self.assertTrue(stage(self.output).is_file())
        self.assertEqual(len(list((self.output / "resumed/restart").iterdir())), 1)

    def test_step_and_date_must_both_match(self):
        self.write_checkpoint(step=120, day=7)
        with self.assertRaisesRegex(ValueError, "checkpoint date"):
            stage(self.output)

    def test_unfinished_run_is_rejected(self):
        self.write_checkpoint(step=119)
        with self.assertRaisesRegex(ValueError, "expected final step"):
            stage(self.output)

    def test_random_state_remains_explicitly_unsupported(self):
        self.write_checkpoint()
        path = self.output / "first_half/ice_in"
        text = path.read_text().replace("wave_spec_type  = 'none'", "wave_spec_type  = 'random'")
        path.write_text(text)
        with self.assertRaisesRegex(ValueError, "random-wave"):
            checkpoint(self.output / "first_half", 120)


if __name__ == "__main__":
    unittest.main()
