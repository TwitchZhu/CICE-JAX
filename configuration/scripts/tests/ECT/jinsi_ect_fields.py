"""Configure and collect one unperturbed gx1 ECT season inside cice_jax092.sif."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import re

from netCDF4 import Dataset, num2date
import numpy as np


HOURS = (0, 1, 6, 24, 120, 720, 1440, 2160)
# source_sha256 from the manifest used for the forty Xingyi perturbations.
BASE_SHA256 = {
    1: "0202efdafcd7c1ac29c943c283f47389c33418a2532768a7281473d217d12c62",
    4: "4d5b7b3578cad079889cd2be60ecbdad94610ffeb34c60919334ffa9e18a6518",
    7: "c2e1b6c7a28f8fd86077b9f839ab830c8aa128eed4c1bbe50f028eb005b9db98",
    10: "c4134e1c9b2023d3988080c8c128bced591825f7b998f746b58ee3227c636607",
}
FIELDS = {"aice": ("aicen", "1"), "hi": ("vicen", "m"), "hs": ("vsnon", "m"),
          "uvel": ("uvel", "m/s"), "vvel": ("vvel", "m/s")}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(case, start, config, base):
    digest = sha256(base)
    if digest != BASE_SHA256[start.month]:
        raise ValueError(f"{base}: SHA-256 {digest} differs from the Xingyi source hash {BASE_SHA256[start.month]}")
    with Dataset(base) as nc:
        if (nc.month, nc.mday, nc.sec) != (start.month, 1, 0):
            raise ValueError(f"Month/day/time mismatch in {base}")
    updates = {
        "ice_ic": "'" + Path(os.path.relpath(base, case)).as_posix() + "'",
        "year_init": "2005", "fyear_init": "2005", "month_init": str(start.month),
        "day_init": "1", "sec_init": "0", "istep0": "0", "use_restart_time": ".false.",
        "dumpfreq": "'h1','h1','d1','d1','d'", "dumpfreq_n": "1,6,1,5,30",
        "histfreq_n": "999,1,1,1,1", "histfreq_base": ",".join(["'init'"] * 5),
        "hist_avg": ",".join([".false."] * 5), "write_ic": ".true.", "write_histrest": ".false.",
        "history_precision": "8", "f_umask": ".true.",
        "f_aicen": "'m'", "f_vicen": "'m'", "f_vsnon": "'m'",
    }
    nml = case / "ice_in"
    text = nml.read_text()
    for key, value in updates.items():
        text, count = re.subn(r"(?m)^([ \t]*" + key + r"[ \t]*=[ \t]*).*$",
                              lambda m: m[1] + value, text)
        if count != 1:
            raise ValueError(f"Expected one {key} entry in {nml}")
    nml.write_text(text)
    config.update(initial_condition=base.name, initial_condition_sha256=digest,
                  initial_namelist_sha256=sha256(nml), ect_start=start.isoformat())
    (case / "case.json").write_text(json.dumps(config, indent=2) + "\n")


def extract(case, start, config, base):
    if sha256(base) != config["initial_condition_sha256"] or sha256(case / "ice_in") != config["initial_namelist_sha256"]:
        raise ValueError(f"Initial condition or namelist changed since preparation: {case}")
    logs = list(case.glob("cice.runlog.*"))
    if len(logs) != 1 or "CICE COMPLETED SUCCESSFULLY" not in logs[0].read_text(errors="replace"):
        raise ValueError(f"Expected one successful run in {case}")
    temporary = case / "fields.partial.nc"
    with Dataset(temporary, "w") as out:
        for dim, size in (("time", len(HOURS)), ("nj", 384), ("ni", 320)):
            out.createDimension(dim, size)
        time = out.createVariable("time", "i4", ("time",))
        time.units = f"hours since {start:%Y-%m-%d} 00:00:00"
        time.calendar = "proleptic_gregorian"
        time[:] = HOURS
        out.createVariable("step", "i4", ("time",))[:] = HOURS
        for name, (_, unit) in FIELDS.items():
            var = out.createVariable(name, "f8", ("time", "nj", "ni"), zlib=True, complevel=1)
            var.units = unit
            var.grid = "U" if name in ("uvel", "vvel") else "T"

        for row, hour in enumerate(HOURS):
            stamp = start + timedelta(hours=hour)
            if hour == 0:
                path = case / "history" / f"iceh_ic.{start:%Y-%m-%d}-00000.nc"
            else:
                path = case / "restart" / f"iced.{stamp:%Y-%m-%d}-{stamp.hour * 3600:05d}.nc"
            with Dataset(path) as nc:
                if hour == 0:
                    t = nc["time"]
                    if len(t) != 1 or num2date(t[0], t.units, t.calendar).isoformat() != start.isoformat():
                        raise ValueError(f"Initial history time mismatch in {path}")
                    for key in ("tmask", "umask", "TLAT", "ULAT"):
                        source = nc[key]
                        if source.dimensions != ("nj", "ni") or source.shape != (384, 320):
                            raise ValueError(f"Unexpected {key} grid in {path}")
                        grid = out.createVariable(key, source.dtype, source.dimensions, zlib=True, complevel=1)
                        grid.units = source.units
                        grid[:] = source[:]
                    tmask = np.asarray(out["tmask"][:]) == 1
                    umask = np.asarray(out["umask"][:]) == 1
                    if not tmask.any() or not umask.any():
                        raise ValueError(f"Empty ocean mask in {path}")
                elif (nc.istep1, nc.myear, nc.mmonth, nc.mday, nc.msec) != (
                        hour, stamp.year, stamp.month, stamp.day, stamp.hour * 3600):
                    raise ValueError(f"Restart step/date mismatch in {path}")
                for name, (key, _) in FIELDS.items():
                    category = key in ("aicen", "vicen", "vsnon")
                    dims = (("time",) if hour == 0 else ())
                    if category:
                        dims += ("nc" if hour == 0 else "ncat",)
                    var = nc[key]
                    if var.dimensions != dims + ("nj", "ni") or var.dtype != np.dtype("f8"):
                        raise ValueError(f"Unexpected dimensions or precision for {key} in {path}")
                    values = var[0] if hour == 0 else var[:]
                    if values.shape != ((5, 384, 320) if category else (384, 320)):
                        raise ValueError(f"Unexpected {key} shape in {path}")
                    ocean = tmask if category else umask
                    valid = values[..., ocean]
                    if np.ma.is_masked(valid) or not np.all(np.isfinite(valid)):
                        raise ValueError(f"Missing or nonfinite ocean {key} in {path}")
                    if hour == 0 and key == "vicen":
                        with Dataset(base) as original:
                            ref = original["vicen"][:][:, ocean]
                            if np.ma.is_masked(ref) or not np.all(np.isfinite(ref)):
                                raise ValueError(f"Invalid ocean vicen in {base}")
                            delta = valid - ref
                        readback = dict(source=base.name, source_sha256=config["initial_condition_sha256"],
                                        ocean_category_values=delta.size, difference_count=int(np.count_nonzero(delta)),
                                        max_abs_difference_m=float(np.max(np.abs(delta))))
                    field = values.sum(axis=0, dtype=np.float64) if category else values
                    out[name][row] = np.ma.masked_where(~ocean, field)
    temporary.replace(case / "fields.nc")
    readback["fields_sha256"] = sha256(case / "fields.nc")
    (case / "initial_check.json").write_text(json.dumps(readback, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("configure", "extract", "check"))
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    case = args.case
    start = datetime.strptime(case.parent.name, "%Y%m%d")
    config = json.loads((case / "case.json").read_text())
    base = case / config["inputdata"] / "CICE_data/ic/gx1" / f"iced_gx1_v6.{start:%Y-%m-%d}.nc"
    if args.action == "configure":
        configure(case, start, config, base)
    elif args.action == "extract":
        extract(case, start, config, base)
    else:
        report = json.loads((case / "initial_check.json").read_text())
        if (report["source_sha256"] != config["initial_condition_sha256"]
                or sha256(case / "ice_in") != config["initial_namelist_sha256"]
                or sha256(case / "fields.nc") != report["fields_sha256"]):
            raise ValueError(f"Checksum mismatch: {case}")
        print(f"{start:%Y-%m-%d}: 8 verified times, initial vicen differences "
              f"{report['difference_count']}/{report['ocean_category_values']}, "
              f"max {report['max_abs_difference_m']:.3g} m")


if __name__ == "__main__":
    main()
