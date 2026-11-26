#!/usr/bin/env bash
# Run from the CICE-JAX root with one GPU selected.
set -euo pipefail
case_dir=${1:?Provide a new case directory}
input_root=${2:?Provide the directory containing CICE_data}
python_bin=${PYTHON:-python}
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"

"$python_bin" cice.setup -c "$case_dir" -g gx1 -s run5day,yi2008 --inputdata "$input_root"
case_dir=$(cd "$case_dir" && pwd)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$case_dir/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1

(
    cd "$case_dir"
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_dump_to=xla --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit__step_radiation_compiled"
    "$python_bin" -u run.py \
        --profile --profile-steps 30 30 --dispatch-diagnostics --gpu-sample --timing-window 31 60 \
        --therm1-batch-size 4096 --therm1-background-group-size 4 \
        --therm1-coalesce-background --therm1-picard-merge-snow \
        --radiation-batch-size 16384 --therm2-rebin-guard
) 2>&1 | tee "$case_dir/run.console"

shopt -s nullglob
profiles=("$case_dir"/profiles/cice.runlog.*)
if (( ${#profiles[@]} != 1 )); then
    printf 'Expected one profile directory in %s\n' "$case_dir" >&2
    exit 1
fi
"$python_bin" configuration/scripts/benchmark_gpu/summarize_dispatch_trace.py "${profiles[0]}" \
    2>&1 | tee "$case_dir/dispatch_trace.console"
