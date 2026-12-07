#!/usr/bin/env bash
# Repeat the Jinsi A800 gx1 90-day run in the native 3090 Conda environment.
set -euo pipefail
case_dir=$(realpath -m "${1:?Provide a new case directory}")
input_root=$(realpath "${2:?Provide the input root containing CICE_data}")
script=$(realpath "$0")
cd "$(dirname "$script")/../../.."
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
unset XLA_FLAGS

python_bin=$(command -v python)
"$python_bin" - <<'PY'
import sys
import jax
import jaxlib

if (sys.version_info[:3], jax.__version__, jaxlib.__version__) != ((3, 11, 15), "0.9.2", "0.9.2"):
    raise SystemExit("Activate the cice_jax092 environment used to build the Jinsi SIF")
PY

create=("$python_bin" -u cice.setup --case "$case_dir" --preset gx1_90day --inputdata "$input_root")
run=("$python_bin" -u "$case_dir/run.py"
     --sustained-gpu --timing-window 31 60 --profile --profile-steps 65 65
     --dispatch-diagnostics --therm1-batch-percent 10 --therm1-batch-alignment 1
     --radiation-batch-size 16384 --therm2-rebin-guard)
"${create[@]}"
cp -- "$script" "$case_dir/"
{
    printf 'cd %q\n' "$PWD"
    for name in CUDA_VISIBLE_DEVICES JAX_PLATFORMS JAX_ENABLE_X64 XLA_PYTHON_CLIENT_PREALLOCATE \
                OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS; do
        printf 'export %s=%q\n' "$name" "${!name}"
    done
    printf 'unset XLA_FLAGS\n'
    printf '%q ' "${create[@]}"; printf '\n'
    printf '%q ' "${run[@]}"; printf '\n'
} > "$case_dir/run_commands.txt"
exec "${run[@]}"
