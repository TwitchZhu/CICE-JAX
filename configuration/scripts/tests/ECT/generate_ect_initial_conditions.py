"""Generate the 2005 gx1 ECT initial conditions for the ten Intel members."""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cice_data", type=Path, help="CICE_data directory containing ic/ and grid/")
    args = parser.parse_args()
    ic_dir = args.cice_data / "ic" / "gx1"
    grid_dir = args.cice_data / "grid" / "gx1"
    output = ic_dir / "ect_2005"
    if output.exists():
        parser.exit(1, f"Output already exists: {output}\n")

    kmt = np.fromfile(grid_dir / "kmt_gx1.bin", dtype=">i4").reshape(384, 320)
    ocean = kmt > 0
    with Dataset(grid_dir / "cice62_gx1_wghtmask.nc") as grid:
        latitude = np.ma.filled(grid["TLAT"][:], np.nan)
        cell_area = np.ma.filled(grid["tarea"][:], np.nan)
    if not (np.all(np.abs(latitude[ocean]) <= 90) and np.all(np.isfinite(cell_area[ocean]))
            and np.all(cell_area[ocean] > 0)):
        raise ValueError("Invalid T-grid latitude or cell area in the gx1 ocean mask")

    # icepack_init_itd: five categories, kcatbound=0, kitd=1.
    # rebin uses the four interior boundaries; the thickest category is open-ended.
    edges = [0.0]
    for i in range(4):
        edges.append(edges[-1] + 0.6 + 9.0 * (1.0 + np.tanh(3.0 * (i / 5.0 - 1.0))))
    edges = np.array([*edges, np.inf])
    master_seed = 2005
    rows = []
    with TemporaryDirectory(dir=ic_dir, prefix=".ect_") as temp:
        staging = Path(temp) / output.name
        for month in (1, 4, 7, 10):
            date = f"2005{month:02d}01"
            source = ic_dir / f"iced_gx1_v6.2005-{month:02d}-01.nc"
            with Dataset(source) as initial:
                if (initial.month, initial.mday, initial.sec) != (month, 1, 0):
                    raise ValueError(f"Unexpected initial time in {source}")
                if any(initial[key].dimensions != ("ncat", "nj", "ni")
                       or initial[key].shape != (5, 384, 320) for key in ("aicen", "vicen")):
                    raise ValueError(f"Unexpected category grid in {source}")
                aicen = np.ma.filled(initial["aicen"][:], np.nan)
                volume = initial["vicen"][:]
                vicen = np.ma.getdata(volume)
                valid_volume = ~np.ma.getmaskarray(volume)
            source_hash = sha256(source)
            down = np.nextafter(vicen, vicen.dtype.type(-np.inf))
            up = np.nextafter(vicen, vicen.dtype.type(np.inf))
            eligible = ocean & (aicen > 1e-11) & (aicen <= 1) & valid_volume
            eligible &= (down > 0) & np.isfinite(up)
            # Divide in model precision after taking neighbours in storage precision.
            divisor = np.where(eligible, aicen, 1.0).astype(np.float64)
            eligible &= down / divisor > edges[:-1, None, None]
            eligible &= up / divisor <= edges[1:, None, None]
            cats, j, i = np.nonzero(eligible)
            north = latitude[j, i] >= 0
            if not (north.any() and (~north).any()):
                raise ValueError(f"Expected eligible ice in both hemispheres for {date}")

            for member in range(1, 11):
                label = f"m{member:02d}"
                member_path = Path(date) / label / "iced_perturbed.nc"
                target = staging / member_path
                target.parent.mkdir(parents=True)
                shutil.copyfile(source, target)
                rng = np.random.Generator(np.random.PCG64([master_seed, int(date), member]))
                positive = rng.integers(2, size=len(cats), dtype=np.uint8)
                changed = vicen.copy()
                changed[eligible] = np.where(positive, up[eligible], down[eligible])
                with Dataset(target, "r+") as dataset:
                    dataset["vicen"][:] = changed
                with Dataset(target) as dataset:
                    dataset.set_auto_maskandscale(False)
                    if not np.array_equal(dataset["vicen"][:], changed, equal_nan=True):
                        raise ValueError(f"Readback mismatch in {target}")
                delta_m3 = (changed[eligible].astype(np.float64) - vicen[eligible]) * cell_area[j, i]
                rows.append(dict(date=date, member=label, master_seed=master_seed, rng="PCG64",
                                 source=source.name, source_sha256=source_hash,
                                 file=member_path.as_posix(), sha256=sha256(target),
                                 north_count=int(north.sum()), south_count=int((~north).sum()),
                                 north_delta_m3=delta_m3[north].sum(), south_delta_m3=delta_m3[~north].sum()))
            print(f"{date}: prepared 10 members", flush=True)
        with (staging / "perturbations.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        staging.rename(output)
    print(f"Generated 40 initial conditions and perturbations.csv in {output}")


if __name__ == "__main__":
    main()
