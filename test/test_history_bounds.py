"""Grid vertex orientation, boundary extrapolation and NetCDF metadata."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

from cicecore.cicedyn.infrastructure import ice_grid as grid
from cicecore.cicedyn.infrastructure.io.io_netcdf import ice_history_write as history


class HistoryBoundsTest(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.arange(6.0), np.arange(6.0), indexing="ij")
        settings = [(grid, name, np.ones((6, 6))) for name in grid._HORIZ]
        settings += [
            (grid, "TLON", x + 0.5), (grid, "TLAT", y + 0.5),
            (grid, "ULON", x + 1), (grid, "ULAT", y + 1),
            (grid, "NLON", x + 0.5), (grid, "NLAT", y + 1),
            (grid, "ELON", x + 1), (grid, "ELAT", y + 0.5),
            (grid, "history_bounds", {}),
            (grid, "physical_bounds", lambda: (1, 4, 1, 4)),
            (grid, "icepack_query_parameters", lambda *args: {"rad_to_deg": 1.0}),
        ]
        for module, name, value in settings:
            setting = patch.object(module, name, value)
            setting.start()
            self.addCleanup(setting.stop)

    def test_vertices_are_sw_se_ne_nw_and_edges_extrapolate(self):
        grid.gridbox_bounds()
        np.testing.assert_array_equal(grid.history_bounds["lont_bounds"][:, 1, 1], [2, 3, 3, 2])
        np.testing.assert_array_equal(grid.history_bounds["latt_bounds"][:, 1, 1], [2, 2, 3, 3])
        np.testing.assert_array_equal(grid.history_bounds["lonu_bounds"][:, -1, -1], [4.5, 5.5, 5.5, 4.5])
        np.testing.assert_array_equal(grid.history_bounds["latu_bounds"][:, -1, -1], [4.5, 4.5, 5.5, 5.5])
        np.testing.assert_array_equal(grid.history_bounds["lonn_bounds"][:, 0, 1], [1, 2, 2, 1])
        np.testing.assert_array_equal(grid.history_bounds["late_bounds"][:, 1, 0], [1, 1, 2, 2])

    def test_grid_file_has_all_bounds_and_coordinate_links(self):
        grid.gridbox_bounds()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "grid.nc"
            namelist = Path(folder) / "ice_in"
            namelist.write_text("&icefields_nml\n f_bounds=.false.\n/\n", encoding="utf-8")
            settings = [
                (history.ice_init, "nml_filename", str(namelist)),
                (history.ice_domain_size, "nx_global", 4),
                (history.ice_domain_size, "ny_global", 4),
                (history.ice_domain_size, "physical_bounds", lambda: (1, 4, 1, 4)),
                (history.ice_calendar, "histfreq", ["g"]),
                (history.ice_calendar, "write_ic", False),
                (history.ice_history_shared, "avail_hist_fields", []),
                (history.ice_history_shared, "hist_avg", [False]),
                (history.ice_history_shared, "history_format", "cdf2"),
                (history.ice_history_shared, "history_precision", 8),
                (history.ice_history_shared, "construct_filename", lambda *args, **kwargs: str(output)),
                (history.ice_arrays_column, "hin_max", np.array([0.0, 1.0, 2.0])),
                (history.ice_arrays_column, "floe_rad_c", np.array([1.0])),
                (history.ice_fileunits, "nu_diag", io.StringIO()),
                (history, "icepack_query_parameters", lambda *args: {"rad_to_deg": 1.0, "secday": 86400.0}),
            ]
            for name, value in (("ncat_hist", 2), ("nzilyr", 1), ("nzslyr", 1),
                                ("nzblyr", 1), ("nzalyr", 1), ("nfsd_hist", 1)):
                settings.append((history.ice_history_shared, name, value))
            for module, name, value in settings:
                setting = patch.object(module, name, value)
                setting.start()
                self.addCleanup(setting.stop)
            history.ice_write_hist(0)
            with netCDF4.Dataset(output) as nc:
                self.assertEqual(len(nc.dimensions["nvertices"]), 4)
                for name in ("TLON", "TLAT", "ULON", "ULAT", "NLON", "NLAT", "ELON", "ELAT"):
                    bound = nc.variables[name].bounds
                    self.assertEqual(nc.variables[bound].dimensions, ("nj", "ni", "nvertices"))
                    np.testing.assert_array_equal(nc.variables[bound][:],
                                                  grid.history_bounds[bound].transpose(2, 1, 0))


if __name__ == "__main__":
    unittest.main()
