"""Binary record integrity, legacy field order and PIO NetCDF axis conventions."""

import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

from cicecore.cicedyn.infrastructure import ice_read_write
from cicecore.cicedyn.infrastructure.io.io_netcdf import ice_restart as restart
from cicecore.cicedyn.dynamics import ice_dyn_eap as eap


def record(payload, endian="<", width=4):
    marker = len(payload).to_bytes(width, "little" if endian == "<" else "big", signed=True)
    return marker + payload + marker


class RestartCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        restart.final_restart()
        settings = (
            (restart.ice_domain_size, "nx_global", 3),
            (restart.ice_domain_size, "ny_global", 3),
            (restart.ice_domain_size, "ncat", 2),
            (restart.ice_domain_size, "nilyr", 1),
            (restart.ice_domain_size, "nslyr", 1),
            (restart.ice_domain_size, "nghost", 1),
            (restart.ice_init, "restart_ext", False),
            (restart.ice_init, "use_restart_time", False),
            (restart.ice_init, "restart_file", "iced"),
            (restart.ice_init, "grid_ice", "B"),
            (restart.ice_init, "runid", "test"),
            (restart.ice_init, "restart_coszen", False),
            (restart.ice_init, "oceanmixed_ice", False),
            (restart.ice_fileunits, "nu_diag", io.StringIO()),
        )
        for module, name, value in settings:
            setting = patch.object(module, name, value)
            setting.start()
            self.addCleanup(setting.stop)
        setting = patch.object(restart, "_scatter_one", side_effect=lambda dest, src, *args: np.copyto(dest, src))
        setting.start()
        self.addCleanup(setting.stop)
        self.addCleanup(restart.final_restart)

    def test_record_endianness_markers_and_corruption(self):
        payload = struct.pack("<dd", 1.0, -2.0)
        for endian in ("<", ">"):
            for width in (4, 8):
                with self.subTest(endian=endian, width=width):
                    encoded = record(payload, endian, width)
                    result, layout = ice_read_write.read_unformatted_record(io.BytesIO(encoded), len(payload))
                    self.assertEqual(result, payload)
                    self.assertEqual(layout, (endian, width))
                    for damaged in (encoded[:-1], encoded[:-width] + bytes(width)):
                        with self.assertRaises(ValueError):
                            ice_read_write.read_unformatted_record(io.BytesIO(damaged), len(payload))

    def test_v4_category_major_and_current_field_major(self):
        categories = ("aicen", "vicen", "vsnon", "Tsfcn", "sice001", "qice001", "qsno001")
        horizontal = ("uvel", "vvel", "scale_factor", "swvdr", "swvdf", "swidr", "swidf", "strocnxT", "strocnyT",
                      "stressp_1", "stressp_3", "stressp_2", "stressp_4", "stressm_1", "stressm_3", "stressm_2", "stressm_4",
                      "stress12_1", "stress12_3", "stress12_2", "stress12_4", "iceumask")
        for legacy in (True, False):
            for endian in ("<", ">"):
                with self.subTest(legacy=legacy, endian=endian):
                    header = struct.pack(endian + ("idd" if legacy else "iddi"),
                                         *([7, 25200.0, -99.0] + ([] if legacy else [2005])))
                    frames = {(name, n): np.arange(9).reshape(3, 3) + 100 * i + 10 * n
                              for i, name in enumerate(categories) for n in range(2)}
                    order = ([(name, n) for n in range(2) for name in categories] if legacy
                             else [(name, n) for name in categories for n in range(2)])
                    path = Path(self.directory.name) / "iced.2005-01-01-25200"
                    with path.open("wb") as stream:
                        stream.write(record(header, endian, 8))
                        for key in order:
                            stream.write(record(frames[key].astype(endian + "f8").tobytes(order="F"), endian, 8))
                        for i, name in enumerate(horizontal):
                            stream.write(record(np.full((3, 3), i, dtype=endian + "f8").tobytes(order="F"), endian, 8))
                    with patch.object(restart.ice_init, "use_restart_time", True), \
                         patch.object(restart.ice_calendar, "set_date_from_timesecs") as date, \
                         patch.object(restart.ice_calendar, "istep0", 0), \
                         patch.object(restart.ice_calendar, "istep1", 0):
                        restart.init_restart_read(str(path))
                        date.assert_called_once_with(25200.0)
                        self.assertEqual(restart.ice_calendar.istep1, 7)
                    for name in categories:
                        out = np.zeros((3, 3, 2))
                        restart.read_restart_field(out, name, 2, False)
                        np.testing.assert_array_equal(out, np.stack([frames[(name, n)] for n in range(2)], axis=-1))
                    # The supplemental age file remains sequential and separate.
                    extra = path.with_name(path.name.replace("iced.", "iced.iage.", 1))
                    extra.write_bytes(record(header, endian, 8) + b"".join(
                        record(np.full((3, 3), 11 + n, dtype=endian + "f8").tobytes(order="F"), endian, 8)
                        for n in range(2)))
                    restart.select_restart_source("iage")
                    age = np.zeros((3, 3, 2))
                    restart.read_restart_field(age, "iage", 2, False)
                    np.testing.assert_array_equal(age[:, :, 1], np.full((3, 3), 12.0))
                    restart.final_restart()

    def test_pio_square_grid_single_category_and_time_records(self):
        expected = np.arange(9, dtype=float).reshape(3, 3)
        for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA", "NETCDF4"):
            with self.subTest(format=fmt), patch.object(restart.ice_domain_size, "ncat", 1):
                path = Path(self.directory.name) / "restart.nc"
                with netCDF4.Dataset(path, "w", format=fmt) as nc:
                    for name, size in (("time", None), ("ni", 3), ("nj", 3), ("ncat", 1)):
                        nc.createDimension(name, size)
                    h = nc.createVariable("uvel", "f8", ("time", "nj", "ni"))
                    c = nc.createVariable("aicen", "f8", ("time", "ncat", "nj", "ni"))
                    h[:] = np.stack([expected.T, (expected + 20).T])
                    c[:] = np.stack([expected.T[None], (expected + 30).T[None]])
                restart.init_restart_read(str(path))
                out = np.zeros((3, 3))
                restart.read_restart_field(out, "uvel", 1, False, nrec=2)
                np.testing.assert_array_equal(out, expected + 20)
                cube = np.zeros((3, 3, 1))
                restart.read_restart_field(cube, "aicen", 1, False, nrec=2)
                np.testing.assert_array_equal(cube[:, :, 0], expected + 30)
                with self.assertRaises(IndexError):
                    restart.read_restart_field(out, "uvel", 1, False, nrec=3)
                restart.final_restart()

    def test_eap_extended_binary_keeps_north_and_east_rim(self):
        path = Path(self.directory.name) / "iced.eap.2005-01-01-00000"
        frames = [np.arange(25, dtype=float).reshape(5, 5) + 100 * i for i in range(8)]
        path.write_bytes(record(struct.pack(">idd", 0, 0.0, -99.0), ">") + b"".join(
            record(frame.astype(">f8").tobytes(order="F"), ">") for frame in frames))
        names = ("a11_1", "a11_3", "a11_2", "a11_4", "a12_1", "a12_3", "a12_2", "a12_4")
        for name in names:
            setting = patch.object(eap, name, np.zeros((5, 5)))
            setting.start()
            self.addCleanup(setting.stop)
        with patch.object(restart, "query_field", return_value=False), \
             patch.object(eap, "_eap_restart_path", return_value=path), \
             patch.object(eap.ice_init, "restart_ext", True), \
             patch.object(eap.ice_domain, "ns_boundary_type", "cyclic"), \
             patch.object(eap, "scatter_global_ext", side_effect=np.copyto):
            eap.read_restart_eap()
        for name, expected in zip(names, frames):
            actual = getattr(eap, name)
            np.testing.assert_array_equal(actual[1:, 1:], expected[1:, 1:])
            np.testing.assert_array_equal(actual[0], 0)
            np.testing.assert_array_equal(actual[:, 0], 0)


if __name__ == "__main__":
    unittest.main()
