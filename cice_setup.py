"""Create a single-GPU CICE-JAX case from a preset or ordered CICE options."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parent


def main():
    scripts = ROOT / "configuration/scripts"
    experiments = json.loads((scripts / "tests/experiments.json").read_text(encoding="utf-8"))
    grids = {"gx3": (100, 116), "gx1": (320, 384), "gbox80": (80, 80)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--case", required=True, type=Path,
                        help="New case directory, relative to the current directory.")
    parser.add_argument("--preset", choices=tuple(experiments),
                        help="Named experiment; cannot be combined with --grid/--set.")
    parser.add_argument("-g", "--grid", choices=tuple(grids),
                        help="Grid for an explicitly composed case (default: gx3).")
    parser.add_argument("-s", "--set", dest="sets",
                        help="Comma-separated namelist options, applied left to right.")
    parser.add_argument("--inputdata", type=Path,
                        help="Input root containing CICE_data/; optional for the internal gbox80 experiments.")
    args = parser.parse_args()
    if args.preset is not None and (args.grid is not None or args.sets is not None):
        parser.error("--preset cannot be combined with --grid/--set")
    preset = args.preset
    if preset is None and args.grid is None and args.sets is None:
        preset = "gx3_5day"
    experiment = experiments[preset] if preset else {}
    grid = experiment.get("grid", args.grid or "gx3")
    if args.inputdata is None and grid != "gbox80":
        parser.error("--inputdata is required for gx3/gx1")
    sets = experiment.get("sets", [] if args.sets is None else args.sets.split(","))
    sets = [name.strip() for name in sets]
    available = {path.name.removeprefix("set_nml.")
                 for path in (scripts / "options").glob("set_nml.*")} - grids.keys()
    for name in sets:
        if name not in available:
            parser.error(f"unsupported namelist option: {name!r}; choose from {', '.join(sorted(available))}. "
                         "medium/long are scheduler settings; qcchk is a Fortran test harness.")

    case = args.case.expanduser().absolute()
    if case.exists() or case.is_symlink():
        parser.error(f"case already exists: {case}; choose a new name")
    case = case.resolve()
    inputdata = (args.inputdata or Path(".")).expanduser().resolve()
    try:
        relative_input = Path(os.path.relpath(inputdata, case)).as_posix()
        relative_source = Path(os.path.relpath(ROOT, case)).as_posix()
    except ValueError as error:
        parser.error(f"case, source and input data must support relative paths: {error}")
    if any(char in relative_input for char in "'\r\n"):
        parser.error("input path cannot contain a single quote or newline in ice_in")

    references = [scripts / "ice_in", scripts / "version.txt"]
    references += [scripts / "options" / f"set_nml.{name}" for name in (grid, *sets)]
    ice_in = references[0].read_text(encoding="utf-8")
    mods = "\n".join(path.read_text(encoding="utf-8") for path in references[2:])
    version = references[1].read_text(encoding="utf-8").strip()
    nx, ny = grids[grid]
    # Keep the official physics; use one full-grid JAX process.
    mods += (f"\nnprocs = 1\nnx_global = {nx}\nny_global = {ny}\n"
             f"block_size_x = {nx}\nblock_size_y = {ny}\nmax_blocks = -1\n"
             "distribution_type = 'roundrobin'\nprocessor_shape = 'slenderX2'\n"
             f"version_name = '{version.replace(' ', '_')}'\n")
    for line in mods.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "!")):
            continue
        name, value = line.split("=", 1)
        pattern = re.compile(r"(?m)^([ \t]*" + re.escape(name.strip()) + r"[ \t]*=[ \t]*).*$")
        ice_in, count = pattern.subn(lambda match: match.group(1) + value.strip(), ice_in)
        if count != 1:
            parser.error(f"expected one namelist entry for {name.strip()}, found {count}")
    ice_in = ice_in.replace("ICE_MACHINE_INPUTDATA", relative_input)
    if "ICE_MACHINE_INPUTDATA" in ice_in or "ICE_SANDBOX" in ice_in:
        parser.error("unresolved input/source placeholder in preset")

    entries = dict(re.findall(r"(?m)^[ \t]*(\w+)[ \t]*=[ \t]*(.*?)[ \t]*$", ice_in))
    required = []
    if entries["ice_ic"].strip("'") != "internal":
        required.append("ice_ic")
    if entries["grid_type"].strip("'") != "rectangular":
        required.append("grid_file")
    if entries["kmt_type"].strip("'") == "file":
        required.append("kmt_file")
    if entries["use_bathymetry"].lower() == ".true.":
        required.append("bathymetry_file")
    for name in required:
        path = (case / entries[name].strip("'")).resolve()
        if not path.is_file():
            parser.error(f"missing input file: {path}")
    prefix = entries["atm_data_type"].strip("'").split("_")[0]
    if prefix in ("JRA55", "JRA55do"):
        forcing = (case / entries["atm_data_dir"].strip("'")).resolve()
        if not forcing.is_dir():
            parser.error(f"missing forcing directory: {forcing}")
        forcing_version = entries["atm_data_version"].strip("'")
        year = int(entries["fyear_init"])
        candidates = [folder / filename
                      for folder in (forcing / prefix / "8XDAILY", forcing / "8XDAILY")
                      for filename in (
                          f"{prefix}_{grid}_03hr_forcing{forcing_version}_{year:04d}.nc",
                          f"{prefix}_03hr_forcing_{grid}{forcing_version}_{year:04d}.nc",
                          f"{prefix}_03hr_forcing{forcing_version}_{year:04d}.nc")]
        if not any(path.is_file() for path in candidates):
            parser.error(f"missing {year} {prefix} forcing file; expected e.g. {candidates[0]}")

    metadata = {
        "preset": preset,
        "grid": grid,
        "sets": sets,
        "configuration": experiment.get("reference", f"composed {grid} / {','.join(sets)}") + "; JAX full grid",
        "source": relative_source,
        "inputdata": relative_input if args.inputdata is not None else None,
        "cice_version": version,
        "initial_namelist_sha256": hashlib.sha256(ice_in.encode("utf-8")).hexdigest(),
        "reference_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in references
        },
    }
    case.mkdir(parents=True)
    (case / "ice_in").write_text(ice_in, encoding="utf-8", newline="\n")
    (case / "case.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                    encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "configuration/scripts/run_case.py", case / "run.py")
    if "comparison" in experiment:
        shutil.copyfile(ROOT / experiment["comparison"], case / "compare_all.py")
    for name in ("history", "restart"):
        (case / name).mkdir()
    print(f"Created CICE-JAX case: {case}")
    print(f"Preset: {preset or 'custom'}; grid: {grid} ({nx}x{ny}); sets: {','.join(sets)}")
    print(f"year_init={entries['year_init']}, dt={entries['dt']} s, "
          f"npt={entries['npt']}, npt_unit={entries['npt_unit']}")
    print(f"Source relative to case: {relative_source}")
    print(f"Input relative to case: {relative_input}")
    print("Run the generated run.py with your CUDA-enabled Python environment.")
    print("Instructions: docs/SERVER_RUN.md in the source repository")


if __name__ == "__main__":
    main()
