#!/usr/bin/env bash
#SBATCH --job-name=cice_gx1_90day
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

cd "${SLURM_SUBMIT_DIR:?Submit from the CICE-JAX source root}"
case_dir="cases/gx1_90day_a800_${SLURM_JOB_ID:?Slurm job ID required}"
input_root=$(realpath ../CICE/input)
sif=./cice_jax092.sif
sha256sum -c cice_jax092.sif.sha256

export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation required}"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_JAX_PLATFORMS=cuda

work_root=$(cd .. && pwd -P)
container=(apptainer exec --cleanenv --bind "$work_root:$work_root" --pwd "$PWD")
create=("${container[@]}" "$sif" python -u cice.setup --case "$case_dir"
        --preset gx1_90day --inputdata "$input_root")
run=("${container[@]}" --nv "$sif" python -u "$case_dir/run.py"
     --sustained-gpu --timing-window 31 60 --profile --profile-steps 65 65
     --dispatch-diagnostics --radiation-batch-size 16384 --therm2-rebin-guard)

echo "Job $SLURM_JOB_ID, case $case_dir"
"${create[@]}"
# Slurm executes a spooled copy. Preserve that exact script before starting the model.
cp -- "$0" "$case_dir/submit_jinsi_gx1_90day.sh"
cp -- cice_jax092.sif.sha256 "$case_dir/"
{
    printf '# Slurm job %s\n' "$SLURM_JOB_ID"
    printf 'cd %q\n' "$PWD"
    for name in APPTAINERENV_CUDA_VISIBLE_DEVICES APPTAINERENV_OMP_NUM_THREADS \
                APPTAINERENV_MKL_NUM_THREADS APPTAINERENV_OPENBLAS_NUM_THREADS APPTAINERENV_JAX_PLATFORMS; do
        printf 'export %s=%q\n' "$name" "${!name}"
    done
    printf '%q ' "${create[@]}"; printf '\n'
    printf '%q ' "${run[@]}"; printf '\n'
} > "$case_dir/run_commands.txt"
exec "${run[@]}"
