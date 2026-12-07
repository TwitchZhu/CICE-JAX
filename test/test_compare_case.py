"""Synthetic case comparisons: time alignment, axes, masks and qualified verdicts."""

from pathlib import Path
import tempfile
import unittest

import netCDF4 as nc
import numpy as np

from configuration.scripts.tests.compare_case import compare_cases, index_records


class CompareCaseTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.a, self.b = self.work / "a", self.work / "b"
        for case in (self.a, self.b):
            (case / "history").mkdir(parents=True)
            (case / "restart").mkdir()
        self.output = self.work / "comparison"

    def history(self, case, name="output.nc", day=1, values=None, reverse=False, interval=None):
        with nc.Dataset(case / "history" / name, "w") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("ni", 2)
            ds.createDimension("nj", 2)
            time = ds.createVariable("time", "f8", ("time",))
            time.units = "days since 2005-01-01"
            time.calendar = "noleap"
            time[:] = day
            if interval is not None:
                ds.createDimension("nbnd", 2)
                bounds = ds.createVariable("time_bounds", "f8", ("time", "nbnd"))
                bounds[:] = [interval]
                time.bounds = "time_bounds"
            dims = ("ni", "nj") if reverse else ("nj", "ni")
            hi = ds.createVariable("hi", "f8", ("time", *dims), fill_value=-999.0)
            hi.units = "m"
            values = np.array([[1., 2.], [3., 4.]]) if values is None else np.asarray(values)
            hi[:] = [values.T if reverse else values]

    def test_dates_not_names_and_dimension_names_on_square_grid(self):
        self.history(self.a, "alpha.nc")
        self.history(self.b, "beta.nc", reverse=True)
        status = compare_cases(self.a, self.b, self.output, kind="history", atol=0)
        self.assertEqual(status, 0)
        self.assertIn("PASS", (self.output / "report.md").read_text(encoding="utf-8"))
        self.assertEqual([p.name for p in self.output.iterdir()], ["report.md"])

    def test_no_threshold_does_not_claim_pass(self):
        self.history(self.a)
        self.history(self.b, values=[[2, 3], [4, 5]])
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history"), 0)
        self.assertIn("未设容差", (self.output / "report.md").read_text(encoding="utf-8"))

    def test_explicit_tolerance_failure_and_zero_reference(self):
        self.history(self.a, values=np.zeros((2, 2)))
        self.history(self.b, values=np.ones((2, 2)))
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history", atol=0, rtol=0), 1)
        self.assertIn("未定义", (self.output / "report.md").read_text(encoding="utf-8"))

    def test_unmatched_time_is_incomplete(self):
        self.history(self.a, day=1)
        self.history(self.b, day=2)
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history", atol=0), 2)

    def test_different_averaging_interval_is_incomplete(self):
        self.history(self.a, day=2, interval=(0, 2))
        self.history(self.b, day=2, interval=(1, 2))
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history"), 2)

    def test_duplicate_time_is_incomplete(self):
        self.history(self.a)
        self.history(self.a, "duplicate.nc")
        self.history(self.b)
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history"), 2)

    def test_mask_and_nan_are_reported_separately(self):
        self.history(self.a, values=[[-999, 2], [3, 4]])
        self.history(self.b, values=[[1, np.nan], [3, 4]])
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history"), 2)
        report = (self.output / "report.md").read_text(encoding="utf-8")
        self.assertIn("mask 不同 1", report)
        self.assertIn("非有限值位置 1", report)

    def test_missing_requested_variable_cannot_pass(self):
        self.history(self.a)
        self.history(self.b)
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history", variables=["aice"], atol=0), 2)

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        sentinel = self.output / "report.md"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            compare_cases(self.a, self.b, self.output)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_requested_log_without_completion_is_incomplete(self):
        self.history(self.a)
        self.history(self.b)
        log = self.a / "cice.runlog"
        log.write_text("istep1: 24\n", encoding="utf-8")
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="history",
                                      atol=0, logs=(log, None)), 2)

    def test_history_accumulator_not_mistaken_for_core_restart(self):
        with nc.Dataset(self.a / "restart" / "iceh_rd.nc", "w") as ds:
            ds.createVariable("aicen", "f8")
            ds.createVariable("avgct", "f8")
        records, issues = index_records(self.a, "restart")
        self.assertFalse(records)
        self.assertEqual(len(issues), 1)
        self.assertIn("no comparable", issues[0])

    def test_optional_restart_calendar_is_reported_as_unverified(self):
        (self.a / "ice_in").write_text("days_per_year=360\nuse_leap_years=.false.\n")
        for case in (self.a, self.b):
            with nc.Dataset(case / "restart" / "iced.nc", "w") as ds:
                ds.setncatts(dict(myear=2005, mmonth=1, mday=6, msec=0, istep1=120))
                ds.createDimension("ni", 1)
                ds.createDimension("nj", 1)
                ds.createVariable("aicen", "f8", ("nj", "ni"))[:] = 0.5
        self.assertEqual(compare_cases(self.a, self.b, self.output, kind="restart", latest=True, atol=0), 0)
        self.assertIn("未验证日历", (self.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
