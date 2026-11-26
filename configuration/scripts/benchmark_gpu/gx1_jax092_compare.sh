#!/usr/bin/env bash
# Compare two scheduling changes against the same gx1 baseline under JAX 0.9.2.
set -euo pipefail
suite=${1:?Provide a new experiment directory}
input=$(realpath "${2:?Provide the input root containing CICE_data}")
reference=${3:-}
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
src=$(cd "$(dirname "$0")/../../.." && pwd)
tools="$src/configuration/scripts/benchmark_gpu"
python_bin=${PYTHON:-python}
test -d "$input/CICE_data"
if [[ -n "$reference" ]]; then
    reference=$(realpath "$reference")
    test -d "$reference/restart" && test -d "$reference/history" || {
        echo "Expected a completed reference case with history and restart outputs" >&2; exit 1;
    }
fi
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
"$python_bin" - <<'PY'
import jax
import jaxlib
import jax.numpy as jnp
if (jax.__version__, jaxlib.__version__) != ("0.9.2", "0.9.2"):
    raise SystemExit(f"Expected JAX/jaxlib 0.9.2, found {jax.__version__}/{jaxlib.__version__}")
devices = jax.devices()
if len(devices) != 1 or devices[0].platform != "gpu":
    raise SystemExit(f"Select one CUDA GPU, found {devices}")
x = jax.jit(lambda a: a + 1)(jnp.array(1, dtype=jnp.float64))
if x.dtype != jnp.float64 or x.item() != 2.0:
    raise SystemExit("FP64 JIT check failed")
print("JAX", jax.__version__, devices[0].device_kind, "FP64 JIT ready")
PY
mkdir "$suite"
suite=$(realpath "$suite")
export JAX_COMPILATION_CACHE_DIR="$suite/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
common=(--profile --profile-steps 30 30 --gpu-sample --timing-window 31 60
        --radiation-batch-size 16384 --therm2-rebin-guard)
for label in baseline async_evp batch8192; do
    case_dir="$suite/$label"
    "$python_bin" "$src/cice.setup" -c "$case_dir" -g gx1 -s run5day,yi2008 --inputdata "$input"
    runner=("$case_dir/run.py")
    flags=(--therm1-batch-size 4096 --therm1-background-group-size 4)
    case "$label" in
        baseline)
            # Capture after the timing window for the independent column replays.
            runner=("$tools/replay_column_batches.py" capture "$case_dir/run.py" --steps 61 --)
            ;;
        async_evp) flags+=(--async-evp-timing) ;;
        batch8192) flags=(--therm1-batch-size 8192 --therm1-background-group-size 2) ;;
    esac
    "$python_bin" -u "${runner[@]}" "${common[@]}" "${flags[@]}" 2>&1 | tee "$suite/$label.console"
done

status=0
"$python_bin" "$tools/compare_gpu_schedule.py" "$suite" ${reference:+"$reference"} || status=1
for label in baseline async_evp batch8192; do
    profiles=("$suite/$label"/profiles/cice.runlog.*)
    "$python_bin" "$tools/summarize_dispatch_trace.py" "${profiles[0]}" --expect-physics-steps 30 30 || status=1
done
for module in therm1 radiation; do
    flags=(--profile)
    if [[ "$module" == therm1 ]]; then flags+=(--picard-stats); fi
    "$python_bin" "$tools/replay_column_batches.py" "$module" "$suite/baseline/${module}_step61.pkl.gz" \
        --output "$suite/${module}_replay.json" "${flags[@]}" || status=1
done
exit "$status"
