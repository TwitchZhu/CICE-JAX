#!/usr/bin/env bash
# Run from the Fortran CICE source root on Xingyi.
set -euo pipefail

action=${1:?Usage: bash xingyi_ect_2005.sh prepare|submit|check|pack RUN_TAG}
tag=${2:?Specify the run tag}
[[ $tag =~ ^ect2005_[a-zA-Z0-9_]+$ ]] || { echo "Use a tag beginning with ect2005_" >&2; exit 1; }
[[ -x ./cice.setup && -d cicecore && -d configuration/scripts/machines ]] || { echo "Run from the Fortran CICE source root" >&2; exit 1; }
case_parent=$(cd .. && pwd)/cice-dirs/cases
root=$case_parent/$tag
index=$root/members.tsv
input_dir=$PWD/input/CICE_data
ensemble=$input_dir/ic/gx1/ect_2005

case "$action" in
prepare)
    for required in configuration/scripts/machines/{env,Macros}.xingyi_intel \
        "$input_dir/forcing/gx1/JRA55/8XDAILY/JRA55_gx1_03hr_forcing_2005.nc"; do
        [[ -r $required ]] || { echo "Missing prerequisite: $required" >&2; exit 1; }
    done
    mkdir -p "$case_parent"
    [[ ! -e $root ]] || { echo "Case group already exists: $root" >&2; exit 1; }
    python3 - "$ensemble" <<'PY'
import csv
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
with (root / "perturbations.csv").open() as stream:
    rows = list(csv.DictReader(stream))
expected = {("2005%02d01" % m, "m%02d" % n) for m in (1, 4, 7, 10) for n in range(1, 11)}
if len(rows) != 40 or {(r["date"], r["member"]) for r in rows} != expected:
    sys.exit("Expected 40 distinct date/member pairs in perturbations.csv")
for row in rows:
    name = Path(row["date"], row["member"], "iced_perturbed.nc")
    if row["file"] != name.as_posix():
        sys.exit("Unexpected manifest path: " + row["file"])
    digest = hashlib.sha256()
    with (root / name).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != row["sha256"]:
        sys.exit("Checksum mismatch: " + str(name))
print("Verified 40 initial conditions")
PY
    mkdir "$root"
    executable=
    for month in 01 04 07 10; do
        date=2005${month}01
        for n in {01..10}; do
            member=m$n
            case_dir=$root/${tag}_${date}_${member}
            ./cice.setup -c "$case_dir" -m xingyi -e intel -g gx1 -p 24x1 \
                -s run90day --ignore-user-set --queue debug
            run_dir=$(awk '$1=="setenv" && $2=="ICE_RUNDIR" {print $3}' "$case_dir/cice.settings")
            [[ $run_dir == /* && ${run_dir##*/} == "${case_dir##*/}" && ! -e $run_dir/cice ]] || { echo "Unexpected or reused run directory: $run_dir" >&2; exit 1; }
            python3 - "$case_dir/ice_in" "$month" "$ensemble/$date/$member/iced_perturbed.nc" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
settings = dict(year_init="2005", fyear_init="2005", month_init=str(int(sys.argv[2])),
                day_init="1", sec_init="0", istep0="0", dt="3600.", npt="90", npt_unit="'d'",
                runtype="'initial'", use_restart_time=".false.", ice_ic="'%s'" % sys.argv[3],
                dumpfreq="'h1','h1','d1','d1','d'", dumpfreq_n="1,6,1,5,30",
                dumpfreq_base="5*'init'", write_ic=".true.", write_histrest=".false.",
                histfreq="'m','x','x','x','x'", histfreq_n="999,1,1,1,1", histfreq_base="5*'init'",
                hist_avg="5*.false.", history_precision="8")
for field in ("aice", "hi", "hs", "uvel", "vvel", "aicen", "vicen", "vsnon"):
    settings["f_" + field] = "'m'"
for key, value in settings.items():
    text, count = re.subn(r"(?im)^([ \t]*" + key + r"[ \t]*=[ \t]*).*$",
                          lambda m: m[1] + value, text)
    if count != 1:
        sys.exit("Expected one %s in %s, found %d" % (key, path, count))
path.write_text(text)
PY
            if [[ -z $executable ]]; then
                (cd "$case_dir" && ./cice.build)
                executable=$run_dir/cice
                test -x "$executable"
                sha256sum "$executable" > "$root/executable.sha256"
            else
                (cd "$case_dir" && ./cice.build --exe "$executable")
                cmp -s "$executable" "$run_dir/cice"
            fi
            printf '%s\t%s\t%s\t%s\n' "$date" "$member" "$case_dir" "$run_dir" >> "$root/members.pending"
        done
    done
    mv "$root/members.pending" "$index"
    echo "Prepared 40 cases: $index"
    ;;
submit)
    [[ $(wc -l < "$index") -eq 40 ]]
    while IFS=$'\t' read -r date member case_dir run_dir; do
        receipt=$case_dir/ect_submission
        if [[ -s $receipt ]]; then continue; fi
        # Reserve before submitting. An interrupted submission requires a queue check.
        mkdir "$case_dir/.submitting" || { echo "Check yhq and $receipt for $case_dir" >&2; exit 1; }
        (cd "$case_dir" && yhbatch -p debug -t 00:30:00 ./cice.run </dev/null) > "$receipt.tmp"
        test -s "$receipt.tmp"
        mv "$receipt.tmp" "$receipt"
        rmdir "$case_dir/.submitting"
        echo "$date $member $(cat "$receipt")"
    done < "$index"
    ;;
check|pack)
    python3 - "$index" "$action" <<'PY'
import csv
import os
import sys
import tarfile
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

index = Path(sys.argv[1])
pack = sys.argv[2] == "pack"
with index.open() as stream:
    rows = list(csv.reader(stream, delimiter="\t"))
expected = {("2005%02d01" % m, "m%02d" % n) for m in (1, 4, 7, 10) for n in range(1, 11)}
if len(rows) != 40 or any(len(row) != 4 for row in rows) or {tuple(row[:2]) for row in rows} != expected:
    sys.exit("Expected exactly 40 distinct date/member entries in " + str(index))
files = [(index, index.name), (index.parent / "executable.sha256", "executable.sha256")]
complete = 0
for date, member, case_dir, run_dir in rows:
    case = Path(case_dir)
    run = Path(run_dir)
    start = datetime.strptime(date, "%Y%m%d")
    snapshots = [run / "history" / ("iceh_ic.%s-00000.nc" % start.strftime("%Y-%m-%d"))]
    for hour in (1, 6, 24, 120, 720, 1440, 2160):
        stamp = start + timedelta(hours=hour)
        name = "iced.%s-%05d.nc" % (stamp.strftime("%Y-%m-%d"), stamp.hour * 3600)
        snapshots.append(run / "restart" / name)
    missing = [str(p) for p in snapshots if not p.is_file() or p.stat().st_size == 0]
    logs = sorted(run.glob("cice.runlog.*"))
    if missing or not logs or "COMPLETED SUCCESSFULLY" not in logs[-1].read_text(errors="replace"):
        print(date, member, "check latest run log and snapshots:", *missing)
        continue
    complete += 1
    if pack:
        for p in snapshots + [case / "ice_in", logs[-1]]:
            files.append((p, "%s/%s/%s" % (date, member, p.name)))
        if (date, member) == ("20050101", "m01"):
            for name in ("cice.settings", "env.xingyi_intel", "Macros.xingyi_intel"):
                files.append((case / name, "build/" + name))
            build_logs = sorted((case / "logs").glob("cice.bldlog.*"))
            if not build_logs:
                build_logs = sorted((run / "compile").glob("cice.bldlog.*"))
            if not build_logs:
                sys.exit("Missing cice.bldlog.* for " + str(case))
            files.append((build_logs[-1], "build/" + build_logs[-1].name))
print("%d/40 members have a success log and all eight sampling times" % complete)
if complete != 40:
    sys.exit(1)
if pack:
    for source, _ in files:
        if not source.is_file() or source.stat().st_size == 0:
            sys.exit("Missing or empty: " + str(source))
    output = index.parent / (index.parent.name + "_intel_results.tar.gz")
    if output.exists():
        sys.exit("Archive already exists: " + str(output))
    with TemporaryDirectory(dir=str(index.parent)) as temp:
        partial = Path(temp) / output.name
        with tarfile.open(str(partial), "w:gz", compresslevel=1, dereference=True) as archive:
            for source, name in files:
                archive.add(str(source), arcname=index.parent.name + "/" + name, recursive=False)
        os.link(str(partial), str(output))
    print("FTP download (%d files): %s" % (len(files), output))
PY
    ;;
*) echo "Expected prepare, submit, check or pack" >&2; exit 1 ;;
esac
