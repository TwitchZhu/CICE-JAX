#!/usr/bin/env bash
#SBATCH --job-name=cice_ect
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

action=${1:?Expected prepare, submit, check or pack}
tag=${2:?Use a run tag such as ect2005_01}
[[ $tag =~ ^ect2005_[a-zA-Z0-9_]+$ ]] || { echo "Invalid ECT run tag: $tag" >&2; exit 1; }
if [[ $action == run ]]; then cd "${SLURM_SUBMIT_DIR:?}"; fi
test -f cice.setup
suite="cases/$tag"
sif=cice_jax092.sif
helper=configuration/scripts/tests/ECT/jinsi_ect_fields.py
container=(apptainer exec --cleanenv --bind "$(cd .. && pwd -P)" --pwd "$PWD")
months=(01 04 07 10)

case "$action" in
prepare)
    sha256sum -c "$sif.sha256"
    mkdir -p cases
    mkdir "$suite"
    for m in "${months[@]}"; do
        dir="$suite/2005${m}01/unperturbed"
        "${container[@]}" "$sif" python cice.setup -c "$dir" -g gx1 -s run90day --inputdata ../CICE/input
        "${container[@]}" "$sif" python "$helper" configure "$dir"
    done
    cp "$sif.sha256" "$suite/"
    touch "$suite/prepared"
    ;;
submit)
    test -f "$suite/prepared"
    # Prefer the site's advertised typed A800 GRES when available.
    gpu_type=$(sinfo -h -N -p gpu -o '%G' | tr ',' '\n' | sed -nE 's/^gpu:([^:]*[aA]800[^:]*):[0-9]+.*/\1/p' | sort -u | sed -n '1p')
    gres=gpu:1
    if [[ -n $gpu_type ]]; then gres="gpu:$gpu_type:1"; fi
    mkdir "$suite/submission" || { echo "See $suite/submission for the existing submission" >&2; exit 1; }
    if job=$(sbatch --parsable --gres="$gres" "$0" run "$tag"); then
        printf '%s\n' "${job%%;*}" > "$suite/submission/job_id"
        echo "Submitted job $job ($gres): January, April, July, October in sequence."
    else
        rmdir "$suite/submission"
        exit 1
    fi
    ;;
run)
    test -f "$suite/prepared"
    sha256sum -c "$suite/$sif.sha256"
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Expected Slurm GPU assignment}"
    export APPTAINERENV_JAX_PLATFORMS=cuda APPTAINERENV_JAX_ENABLE_X64=true
    export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
    export APPTAINERENV_MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" APPTAINERENV_OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    {
        echo "job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
        git rev-parse HEAD 2>/dev/null || true
        find cicecore icepack -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum
        "${container[@]}" --nv "$sif" python -c '
import jax, jaxlib, sys
devices = jax.devices()
print(sys.version, jax.__version__, jaxlib.__version__, [(d.platform, d.device_kind) for d in devices], "x64:", jax.config.x64_enabled)
if (jax.__version__, jaxlib.__version__) != ("0.9.2", "0.9.2") or not jax.config.x64_enabled or len(devices) != 1 or "A800" not in devices[0].device_kind.upper():
    sys.exit("Expected JAX/jaxlib 0.9.2, FP64, and one visible A800")
'
    } > "$suite/environment.txt"
    cat "$suite/environment.txt"
    for m in "${months[@]}"; do
        dir="$suite/2005${m}01/unperturbed"
        echo "Starting $dir on job $SLURM_JOB_ID"
        "${container[@]}" --nv "$sif" python -u "$dir/run.py"
        "${container[@]}" "$sif" python "$helper" extract "$dir"
    done
    ;;
check|pack)
    files=(environment.txt "$sif.sha256" submission/job_id)
    for m in "${months[@]}"; do
        season="2005${m}01/unperturbed"
        dir="$suite/$season"
        "${container[@]}" "$sif" python "$helper" check "$dir"
        logs=("$dir"/cice.runlog.*)
        [[ ${#logs[@]} == 1 && -s ${logs[0]} ]]
        for name in fields.nc initial_check.json ice_in case.json "${logs[0]##*/}"; do
            files+=("$season/$name")
        done
    done
    echo "4/4 seasons complete"
    if [[ $action == pack ]]; then
        job=$(cat "$suite/submission/job_id")
        archive="$suite/${tag}_jax_results.tar.gz"
        [[ ! -e $archive ]] || { echo "Archive already exists: $archive" >&2; exit 1; }
        tmp=$(mktemp "$suite/.jax-results.XXXXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        src=$PWD
        tar -czf "$tmp" -C "$suite" "${files[@]}" -C "$src" "cice_ect-$job.out" "cice_ect-$job.err"
        ln "$tmp" "$archive"
        echo "FTP download: $archive"
    fi
    ;;
*) echo "Expected prepare, submit, check or pack" >&2; exit 1 ;;
esac
