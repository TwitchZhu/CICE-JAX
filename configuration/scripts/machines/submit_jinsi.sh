#!/bin/bash
#SBATCH --job-name=cice_jax
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=10-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the CICE-JAX project root}"
case_path="${1:?Usage: sbatch submit_jinsi.sh cases/CASE_NAME [--preset PRESET --inputdata INPUT_ROOT] [-- run.py options]}"
shift
preset=""
inputdata="../CICE/input"
while (($#)); do
    case "$1" in
        --preset)
            preset="${2:?--preset requires a preset name}"
            shift 2
            ;;
        --inputdata)
            inputdata="${2:?--inputdata requires an input root}"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        *) break ;;
    esac
done
test -f cice.setup
sif="${CICE_JAX_SIF:-./cice_jax.sif}"
test -f "${sif}"
command -v apptainer >/dev/null

# Bind the common parent to include sibling CICE/input data as well as source.
work_root="$(cd .. && pwd)"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm did not assign a visible GPU}"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_JAX_PLATFORMS=cuda

if [[ -n "${preset}" ]]; then
    apptainer exec --cleanenv --bind "${work_root}:${work_root}" --pwd "${PWD}" \
        "${sif}" python -u cice.setup --case "${case_path}" \
        --preset "${preset}" --inputdata "${inputdata}"
fi
test -f "${case_path}/case.json"
test -f "${case_path}/run.py"

exec apptainer exec --nv --cleanenv --bind "${work_root}:${work_root}" --pwd "${PWD}" \
    "${sif}" python -u "${case_path}/run.py" "$@"
