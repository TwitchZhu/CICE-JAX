"""Check compile/output subtraction without adding nested stage durations."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TimingReportTest(unittest.TestCase):
    def test_nested_stage_partition(self):
        script = Path(__file__).resolve().parents[1] / "configuration/scripts/summarize_timing.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "run.log"
            log.write_text(
                "TIMING step=1 stage=physics seconds=5 sync_seconds=0 step_stage_seconds=5 start_monotonic=0 end_monotonic=5\n"
                "TIMING step=1 stage=physics.horizontal.evp seconds=2 sync_seconds=0 step_stage_seconds=2 start_monotonic=2 end_monotonic=4\n"
                "TIMING_WALL step=1 seconds=5\n"
                "TIMING step=2 stage=physics seconds=3 sync_seconds=0 step_stage_seconds=3 start_monotonic=5 end_monotonic=8\n"
                "TIMING_WALL step=2 seconds=3\n"
                "TIMING_TOTAL completed=true compilation_measured=true wall_seconds=8\n"
                "TIMING_INTERVAL phase=run start_monotonic=0 end_monotonic=1\n"
                "TIMING_INTERVAL phase=compile start_monotonic=1 end_monotonic=3\n"
                "TIMING_INTERVAL phase=run start_monotonic=3 end_monotonic=4\n"
                "TIMING_INTERVAL phase=history.write start_monotonic=4 end_monotonic=5\n"
                "TIMING_INTERVAL phase=run start_monotonic=5 end_monotonic=8\n")
            subprocess.run([sys.executable, str(script), str(log), "--output", str(root / "out")],
                           check=True, capture_output=True)
            with (root / "out/steps.csv").open() as stream:
                row, async_row = csv.DictReader(stream)
            self.assertEqual(float(row["compile_seconds"]), 2.)
            self.assertEqual(float(row["execution_seconds"]), 2.)
            self.assertEqual(float(row["output_seconds"]), 1.)
            self.assertEqual(float(row["evp_compile_seconds"]), 1.)
            self.assertEqual(float(row["evp_execution_seconds"]), 1.)
            self.assertEqual(async_row["evp_compile_seconds"], "")
            self.assertEqual(async_row["evp_execution_seconds"], "")
            self.assertEqual(float(async_row["execution_seconds"]), 3.)


if __name__ == "__main__":
    unittest.main()
