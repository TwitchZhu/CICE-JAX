#!/usr/bin/env bash
#SBATCH --job-name=cice_arctic_grad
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
[[ $# -le 1 && ${1-gx1} == gx1 ]] || { echo "Usage: $0 [gx1]" >&2; exit 2; }
suite=${CICE_GRADIENT_SUITE:-cases/gx1_arctic_gradient_20050101_a800}
job_dir="$suite/jobs/${SLURM_JOB_ID:?Slurm job ID required}"
sif=cice_jax092.sif
mkdir -p "$job_dir"
# Cover case creation as well as the Python run when two jobs use the same suite.
exec 9>"$suite/job.lock"
flock -n 9 || { echo "Another job is using $suite" >&2; exit 1; }
cp -- "$0" "$job_dir/submit_jinsi_a800.sh"
sha256sum -c "$sif.sha256"
cp -- "$sif.sha256" "$job_dir/"

export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Expected a Slurm GPU allocation}"
export APPTAINERENV_CICE_REQUIRE_A800_80GB=1
work_root=$(cd .. && pwd -P)
run=(apptainer exec --cleanenv --nv --bind "$work_root:$work_root" --pwd "$PWD"
     "$sif" bash configuration/scripts/tests/arctic_gradient/run_3090.sh
     "$suite/case" ../CICE/input gx1)
{
    printf 'cd %q\n' "$PWD"
    printf 'export APPTAINERENV_CUDA_VISIBLE_DEVICES=%q\n' "$CUDA_VISIBLE_DEVICES"
    printf 'export APPTAINERENV_CICE_REQUIRE_A800_80GB=1\n'
    printf '%q ' "${run[@]}"; printf '\n'
} > "$job_dir/run_commands.txt"
echo "Slurm job $SLURM_JOB_ID on $(hostname), case $suite/case"
exec "${run[@]}"
