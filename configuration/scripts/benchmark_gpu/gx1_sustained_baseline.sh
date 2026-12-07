#!/usr/bin/env bash
# Record one FP64 gx1 baseline with one-second device-wide GPU telemetry.
set -euo pipefail
case_dir=$(realpath -m "${1:?Provide a new case directory}")
input=$(realpath "${2:?Provide the input root containing CICE_data}")
shift 2
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
src=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$src"
python - <<'PY'
import sys
from pathlib import Path

import jax
import jaxlib

build = Path(sys.prefix, "conda-meta", "jaxlib-0.9.2-cuda129_py311h6689f8c_200.json")
if (not build.is_file() or sys.version_info[:3] != (3, 11, 15)
        or (jax.__version__, jaxlib.__version__) != ("0.9.2", "0.9.2")):
    raise SystemExit("Activate the cice_jax092 environment created from the current environment.yml")
print("GPU environment:", sys.executable, build.stem)
PY
python cice.setup -c "$case_dir" -g gx1 -s run5day,yi2008 --inputdata "$input"
if command -v conda >/dev/null; then
    conda list --explicit -p "$(python -c 'import sys; print(sys.prefix)')" > "$case_dir/conda-explicit.txt"
else
    # A packed SIF retains package records but runs without the Conda CLI.
    python - > "$case_dir/conda-explicit.txt" <<'PY'
import json
import sys
from pathlib import Path

print("@EXPLICIT")
for record in sorted(Path(sys.prefix, "conda-meta").glob("*.json")):
    print(json.loads(record.read_text())["url"])
PY
fi
find cicecore icepack -name '*.py' -type f -print0 | sort -z | xargs -0 sha256sum > "$case_dir/source_sha256.txt"
sha256sum cice.setup cice_setup.py environment.yml configuration/scripts/{run_case,summarize_timing}.py >> "$case_dir/source_sha256.txt"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$case_dir/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
cd "$case_dir"
python -u run.py --sustained-gpu --timing-window 31 60 \
    --radiation-batch-size 16384 --therm2-rebin-guard "$@" 2>&1 | tee run.console
sha256sum history/*.nc restart/*.nc > output_sha256.txt
