#!/usr/bin/env bash
#SBATCH --job-name=cice_therm1
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the CICE-JAX source root}"
data=$(realpath "${1:?Provide the CICE_data directory or its parent}")
if [[ $(basename "$data") == CICE_data ]]; then data=$(dirname "$data"); fi
for dir in forcing grid ic; do
    test -d "$data/CICE_data/$dir/gx1" || { echo "Missing $data/CICE_data/$dir/gx1" >&2; exit 1; }
done
suite="$PWD/cases/gx1_5day_therm1_a800_${SLURM_JOB_ID}"
mkdir -p "$PWD/cases"
mkdir "$suite"
sha256sum -c cice_jax092.sif.sha256
cp cice_jax092.sif.sha256 "$suite/"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation required}"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_JAX_PLATFORMS=cuda
export APPTAINERENV_XLA_PYTHON_CLIENT_PREALLOCATE=false
apptainer exec --cleanenv --nv --bind "$PWD:$PWD,$data:$data:ro" --pwd "$PWD" \
    cice_jax092.sif bash -seu -o pipefail -- "$suite" "$data" "${2:-10}" "${3:-1}" <<'MATRIX'
suite=$1
data=$2
percent=$3
alignment=$4
scripts="$PWD/configuration/scripts/benchmark_gpu"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv > "$suite/gpu_inventory.csv"
python - <<'PY'
import jax
import jax.numpy as jnp
import jaxlib

device, = jax.devices("cuda")
print("Allocated GPU:", device.device_kind, flush=True)
if "A800" not in device.device_kind.upper():
    raise SystemExit("Select an A800 allocation for this comparison")
assert jax.__version__ == jaxlib.__version__ == "0.9.2"
jax.config.update("jax_enable_x64", True)
y = jax.jit(lambda x: x * x)(jnp.arange(8, dtype=jnp.float64))
assert y.device == device and y.dtype == jnp.float64 and float(y[-1]) == 49
PY
bash "$scripts/gx1_therm1_auto.sh" "$suite/run" "$data" "$percent" "$alignment"
cp "$suite/run/result.json" "$suite/result.json"
MATRIX
