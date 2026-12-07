#!/usr/bin/env bash
set -euo pipefail

script=$(realpath "$0")
src=$(cd "$(dirname "$script")/../../../.." && pwd)
grid=${3:-gx1}
case_name="${grid}_arctic_gradient_20050101"
if [[ $grid == gx3 ]]; then case_name+=_10step; fi
case_dir=$(realpath -m "${1:-$src/../cice-dirs/cases/$case_name}")
input_dir=$(realpath "${2:-$src/../CICE/input}")
cd "$src"
: "${CUDA_VISIBLE_DEVICES:?Select one GPU for the gradient experiment}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
python_bin=$(command -v python)

# Resolve the CUDA process's physical GPU for nvidia-smi, including remapped ordinals.
gpu_uuid=$("$python_bin" - <<'PY'
import os
import subprocess
import sys

import jax
import jaxlib

if (sys.version_info[:3], jax.__version__, jaxlib.__version__) != ((3, 11, 15), "0.9.2", "0.9.2"):
    raise SystemExit("Activate the cice_jax092 environment (Python 3.11.15, JAX/jaxlib 0.9.2)")
if len(jax.devices()) != 1 or jax.default_backend() != "gpu" or not jax.config.x64_enabled:
    raise SystemExit("Select one CUDA GPU and enable FP64")
rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                "--format=csv,noheader,nounits"], text=True)
uuids = set()
for line in rows.splitlines():
    pid, _, uuid = line.partition(",")
    if pid.strip() == str(os.getpid()):
        uuids.add(uuid.strip())
visible = os.environ["CUDA_VISIBLE_DEVICES"]
if len(uuids) == 1:
    uuid = uuids.pop()
elif visible.startswith("GPU-") and "," not in visible:
    uuid = visible
else:
    raise SystemExit("Set CUDA_VISIBLE_DEVICES to the full physical GPU UUID from nvidia-smi -L")
if os.environ.get("CICE_REQUIRE_A800_80GB") == "1":
    info = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=name,memory.total",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    name, memory_mib = info.rsplit(",", 1)
    if ("A800" not in name.upper() or int(memory_mib) < 75 * 1024
            or "MIG" in jax.devices()[0].device_kind.upper() or visible.startswith("MIG-")):
        raise SystemExit(f"Expected one full A800 80 GB, allocated {info} MiB ({visible})")
    print(f"Allocated GPU: {name}, {memory_mib.strip()} MiB, {uuid}", file=sys.stderr)
print(uuid)
PY
)

run=("$python_bin" -u configuration/scripts/tests/arctic_gradient/run_gradient_check.py "$case_dir")
case "$grid" in
    gx1) sets=run100hour ;;
    gx3) sets=run10hour,gx3_arctic_gradient; run+=(--baseline-only) ;;
    *) echo "Expected gx1 or gx3, got $grid" >&2; exit 2 ;;
esac
create=("$python_bin" cice.setup -c "$case_dir" -g "$grid" -s "$sets" --inputdata "$input_dir")
created=false
if [[ ! -d "$case_dir" ]]; then
    "${create[@]}"
    created=true
fi
test -f "$case_dir/ice_in"
"$python_bin" -c 'import json,sys; assert json.load(open(sys.argv[1]))["grid"] == sys.argv[2], "Case grid mismatch"' "$case_dir/case.json" "$grid"
export JAX_COMPILATION_CACHE_DIR="$case_dir/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
mkdir -p "$case_dir/arctic_gradient/launches"
launch=$(mktemp -d "$case_dir/arctic_gradient/launches/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
cp -- "$script" "$launch/"
{
    printf 'cd %q\n' "$src"
    for name in CUDA_VISIBLE_DEVICES JAX_PLATFORMS JAX_ENABLE_X64 XLA_PYTHON_CLIENT_PREALLOCATE \
                JAX_COMPILATION_CACHE_DIR JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS XLA_FLAGS \
                OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS; do
        printf 'export %s=%q\n' "$name" "${!name}"
    done
    if [[ "$created" == true ]]; then
        printf '%q ' "${create[@]}"; printf '\n'
    fi
    printf '%q ' "${run[@]}"; printf '\n'
} > "$launch/run_commands.txt"
nvidia-smi -i "$gpu_uuid" --query-gpu=uuid,name,driver_version --format=csv > "$launch/device.csv"
stdbuf -oL nvidia-smi -i "$gpu_uuid" \
    --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu \
    --format=csv -l 1 > "$launch/gpu.csv" 2> "$launch/gpu.stderr" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
printf 'Launch records: %s\n' "$launch"
"${run[@]}" 2>&1 | tee -a "$case_dir/gradient.console" "$launch/gradient.console"
