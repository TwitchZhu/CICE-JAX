"""QC coverage guards and official-result forwarding without a five-year model run."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import netCDF4 as nc

from configuration.scripts.tests import compare_qc as qc


class QCCompareTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.a, self.b = self.work / "a", self.work / "b"
        for case in (self.a, self.b):
            (case / "history").mkdir(parents=True)
        self.source = self.work / "CICE"
        folder = self.source / "configuration/scripts/tests/QC"
        folder.mkdir(parents=True)
        for name in ("cice.t-test.py", "CICE_t_critical_p0.8.nc", "CICE_Lookup_Table_p0.8_n1825.nc"):
            (folder / name).write_bytes(b"mock reference")

    def history(self, case, days):
        for i, day in enumerate(days):
            with nc.Dataset(case / "history" / f"iceh_inst.{i:04d}.nc", "w") as ds:
                ds.createDimension("time", 1)
                ds.createDimension("nj", 2)
                ds.createDimension("ni", 1)
                time = ds.createVariable("time", "f8", ("time",))
                time.units = "days since 2005-01-01"
                time.calendar = "noleap"
                time[:] = day
                hi = ds.createVariable("hi", "f4", ("time", "nj", "ni"), fill_value=-999)
                hi.units = "m"
                hi[:] = [[[1], [2]]]
                for name, units, values in (("TLAT", "degrees_north", [[-70], [70]]),
                                            ("TLON", "degrees_east", [[0], [0]]),
                                            ("tarea", "m2", [[1], [1]])):
                    variable = ds.createVariable(name, "f8", ("nj", "ni"))
                    variable.units = units
                    variable[:] = values

    def test_short_run_does_not_invoke_official_qc(self):
        output = self.work / "report"
        with patch.object(qc, "run_official") as official:
            self.assertEqual(qc.compare_qc(self.a, self.b, self.source, output), 2)
            official.assert_not_called()
        self.assertEqual([p.name for p in output.iterdir()], ["report.md"])
        self.assertIn("1825", (output / "report.md").read_text(encoding="utf-8"))

    def test_gap_in_daily_sequence(self):
        for case in (self.a, self.b):
            self.history(case, (1, 2, 4))
        with patch.object(qc, "MIN_SAMPLES", 3), self.assertRaisesRegex(ValueError, "cadence"):
            qc.validate_history(self.a, self.b)

    def test_dates_are_aligned_before_official_sort(self):
        self.history(self.a, (1, 2, 3))
        self.history(self.b, (2, 3, 4))
        with patch.object(qc, "MIN_SAMPLES", 3), self.assertRaisesRegex(ValueError, "coverage"):
            qc.validate_history(self.a, self.b)

    def test_small_valid_fixture_checks_daily_means(self):
        for case in (self.a, self.b):
            self.history(case, (1, 2, 3))
        with patch.object(qc, "MIN_SAMPLES", 3):
            keys, means = qc.validate_history(self.a, self.b)
        self.assertEqual(len(keys), 3)
        self.assertEqual(means, [[1.5] * 3, [1.5] * 3])

    def test_official_pass_fail_and_runtime_errors_are_distinct(self):
        for returncode, message, stderr, expected in (
            (0, "Quality Control Test PASSED", "", 0),
            (255, "Quality Control Test FAILED", "", 1),
            (1, "", "Traceback (most recent call last)", 2),
            (0, "", "", 2),
            (0, "Data is bit-for-bit.  No need to run QC test", "", 0),
        ):
            with self.subTest(message=message):
                def launch(args, **kwargs):
                    self.assertIn("module.main()", args[2])
                    self.assertIn("module.plot_data =", args[2])
                    scratch = Path(kwargs["cwd"])
                    self.assertTrue((scratch / "CICE_t_critical_p0.8.nc").is_file())
                    (scratch / "qc_log.txt").write_text(message)
                    return subprocess.CompletedProcess(args, returncode, "", stderr)
                with patch.object(qc.subprocess, "run", side_effect=launch):
                    status, verdict, _, hashes = qc.run_official(self.source, self.a, self.b)
                self.assertEqual(status, expected)
                self.assertEqual(len(hashes), 3)
                if "bit-for-bit" in message:
                    self.assertIn("不代表", verdict)

    def test_missing_reference_tables(self):
        with self.assertRaises(FileNotFoundError):
            qc.run_official(self.work / "missing", self.a, self.b)

    def test_report_is_never_overwritten(self):
        output = self.work / "report"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            qc.compare_qc(self.a, self.b, self.source, output)


if __name__ == "__main__":
    unittest.main()
