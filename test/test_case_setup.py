"""Check standalone case creation without JAX or real forcing datasets."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CaseSetupTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cice_case_")
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.inputdata = self.work / "input data"
        for name in ("ic/gx3/iced_gx3_v5.nc", "grid/gx3/grid_gx3.bin",
                     "grid/gx3/kmt_gx3.bin", "ic/gx1/iced_gx1_v6.2005-01-01.nc",
                     "grid/gx1/grid_gx1.bin", "grid/gx1/kmt_gx1.bin"):
            path = self.inputdata / "CICE_data" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for grid in ("gx3", "gx1"):
            forcing = self.inputdata / "CICE_data/forcing" / grid / "JRA55/8XDAILY"
            forcing.mkdir(parents=True)
            for year in (2005, 2008):
                (forcing / f"JRA55_{grid}_03hr_forcing_{year}.nc").touch()

    def create(self, *extra, entry="cice.setup"):
        return subprocess.run(
            [sys.executable, "-S", str(ROOT / entry), "--case", "runs/new case",
             "--inputdata", "input data", *extra],
            cwd=self.work, text=True, capture_output=True)

    def test_external_case_paths_and_five_day_configuration(self):
        result = self.create()
        self.assertEqual(result.returncode, 0, result.stderr)
        case = self.work / "runs/new case"
        metadata = json.loads((case / "case.json").read_text())
        self.assertEqual((case / metadata["source"]).resolve(), ROOT)
        self.assertEqual((case / metadata["inputdata"]).resolve(), self.inputdata)
        self.assertFalse(Path(metadata["source"]).is_absolute())
        self.assertFalse(Path(metadata["inputdata"]).is_absolute())
        nml = (case / "ice_in").read_text()
        entries = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", nml))
        expected = {
            "nprocs": "1", "nx_global": "100", "ny_global": "116",
            "block_size_x": "100", "block_size_y": "116",
            "year_init": "2005", "dt": "3600.0", "npt_unit": "'d'", "npt": "5",
            "diagfreq": "1", "dumpfreq": "'d'", "dumpfreq_n": "5",
            "ktherm": "2", "ndte": "240", "advection": "'remap'",
        }
        for key, value in expected.items():
            self.assertEqual(entries[key], value, key)
        self.assertNotIn("ICE_MACHINE_INPUTDATA", nml)
        self.assertEqual((case / entries["ice_ic"].strip("'")).resolve(),
                         self.inputdata / "CICE_data/ic/gx3/iced_gx3_v5.nc")
        for name in ("run.py", "compare_all.py"):
            compile((case / name).read_text(encoding="utf-8"), name, "exec")
        # Help must work before importing GPU packages or starting a simulation.
        help_result = subprocess.run(
            [sys.executable, "-S", str(case / "run.py"), "--help"],
            cwd=self.work, text=True, capture_output=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--profile", help_result.stdout)
        self.assertIn("--detailed-timing", help_result.stdout)
        self.assertIn("--therm1-batch-size", help_result.stdout)
        self.assertIn("--radiation-batch-size", help_result.stdout)
        self.assertIn("--therm2-rebin-guard", help_result.stdout)
        self.assertFalse(list(case.glob("cice.runlog.*")))

    def test_existing_case_is_not_modified(self):
        self.assertEqual(self.create().returncode, 0)
        case = self.work / "runs/new case"
        (case / "ice_in").write_text("user configuration")
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("case already exists", result.stderr)
        self.assertEqual((case / "ice_in").read_text(), "user configuration")

    def test_missing_input_leaves_no_case(self):
        (self.inputdata / "CICE_data/grid/gx3/kmt_gx3.bin").unlink()
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing input file", result.stderr)
        self.assertFalse((self.work / "runs").exists())

    def test_python_entry_and_unknown_preset(self):
        result = self.create("--preset", "not_a_preset")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.work / "runs").exists())
        result = self.create(entry="cice_setup.py")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gx1_ninety_days_uses_2008_forcing_and_2005_initial_state(self):
        result = self.create("-g", "gx1", "-s", "run90day,yi2008")
        self.assertEqual(result.returncode, 0, result.stderr)
        case = self.work / "runs/new case"
        entries = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", (case / "ice_in").read_text()))
        expected = {"nx_global": "320", "ny_global": "384", "nprocs": "1",
                    "block_size_x": "320", "block_size_y": "384", "dt": "3600.0",
                    "npt": "90", "npt_unit": "'d'", "year_init": "2008", "fyear_init": "2008",
                    "use_leap_years": ".true.", "use_restart_time": ".false.",
                    "dumpfreq": "'d'", "dumpfreq_n": "30"}
        for key, value in expected.items():
            self.assertEqual(entries[key], value, key)
        self.assertIn("iced_gx1_v6.2005-01-01.nc", entries["ice_ic"])
        self.assertFalse((case / "compare_all.py").exists())
        metadata = json.loads((case / "case.json").read_text())
        self.assertEqual(metadata["sets"], ["run90day", "yi2008"])

    def test_missing_selected_forcing_year_leaves_no_case(self):
        (self.inputdata / "CICE_data/forcing/gx1/JRA55/8XDAILY/JRA55_gx1_03hr_forcing_2008.nc").unlink()
        result = self.create("--preset", "gx1_90day")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing 2008 JRA55 forcing file", result.stderr)
        self.assertFalse((self.work / "runs").exists())

    def test_options_override_left_to_right(self):
        result = self.create("-g", "gx3", "-s", "run90day,run5day,diag24,diag1")
        self.assertEqual(result.returncode, 0, result.stderr)
        nml = (self.work / "runs/new case/ice_in").read_text()
        entries = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", nml))
        self.assertEqual(entries["npt"], "5")
        self.assertEqual(entries["dumpfreq_n"], "5")
        self.assertEqual(entries["diagfreq"], "1")

    def test_conflicting_and_unsupported_options(self):
        for options in (("--preset", "gx1_90day", "-g", "gx1"),
                        ("--preset", "gx3_5day", "-s", "run90day"),
                        ("-s", "medium"), ("-s", "qcchk"), ("-s", "gx1"),
                        ("-s", "../run90day"), ("-s", "run90day,")):
            with self.subTest(options=options):
                result = self.create(*options)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.work / "runs").exists())

    def test_long_experiment_presets(self):
        for preset in ("gx1_90day", "gx3_90day", "gx3_1year", "gx1_qc", "gx3_qc"):
            with self.subTest(preset=preset):
                result = self.create("--preset", preset, "--case", f"runs/{preset}")
                self.assertEqual(result.returncode, 0, result.stderr)
                case = self.work / "runs" / preset
                entries = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", (case / "ice_in").read_text()))
                self.assertFalse((case / "compare_all.py").exists())
                self.assertEqual(entries["dt"], "3600.0")
                if preset.endswith("qc"):
                    expected = {"npt": "5", "npt_unit": "'y'", "use_leap_years": ".false.",
                                "year_init": "2005", "fyear_init": "2005", "ycycle": "1",
                                "dumpfreq": "'m'", "dumpfreq_n": "12",
                                "histfreq": "'d','x','x','x','x'"}
                elif preset.endswith("1year"):
                    expected = {"npt": "1", "npt_unit": "'y'", "year_init": "2005", "diagfreq": "24"}
                else:
                    expected = {"npt": "90", "npt_unit": "'d'", "year_init": "2008", "fyear_init": "2008"}
                for key, value in expected.items():
                    self.assertEqual(entries[key], value, key)

    def test_box_presets_use_internal_data(self):
        for preset, steps in (("box2001", "240"), ("boxslotcyl", "288")):
            with self.subTest(preset=preset):
                result = subprocess.run(
                    [sys.executable, "-S", str(ROOT / "cice.setup"),
                     "--case", f"runs/{preset}", "--preset", preset],
                    cwd=self.work, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                case = self.work / "runs" / preset
                nml = (case / "ice_in").read_text()
                entries = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", nml))
                expected = {"nx_global": "80", "ny_global": "80", "nprocs": "1",
                            "ice_ic": "'internal'", "grid_type": "'rectangular'",
                            "kmt_type": "'default'", "atm_data_type": "'box2001'",
                            "ocn_data_type": "'box2001'", "npt": steps, "npt_unit": "'1'"}
                if preset == "boxslotcyl":
                    expected.update(nilyr="1", ktransport="1", kdyn="-1")
                else:
                    expected.update(days_per_year="360", use_leap_years=".false.", kdyn="1")
                for key, value in expected.items():
                    self.assertEqual(entries[key], value, key)
                metadata = json.loads((case / "case.json").read_text())
                self.assertIsNone(metadata["inputdata"])
                self.assertFalse((case / "compare_all.py").exists())


if __name__ == "__main__":
    unittest.main()
