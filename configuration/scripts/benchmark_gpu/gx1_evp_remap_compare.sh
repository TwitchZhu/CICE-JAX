#!/usr/bin/env bash
# Compare the accepted OPT-018 source and the EVP/remap candidate on the selected GPU.
set -euo pipefail
suite=${1:?Provide a fresh suite directory}
input=$(realpath "${2:?Provide the input root containing CICE_data}")
src=$(realpath "${3:-$PWD}")
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
test -f "$src/cice.setup"
test -d "$input/CICE_data"
mkdir "$suite"
suite=$(realpath "$suite")
python_bin=${PYTHON:-python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$suite/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export PYTHONPYCACHEPREFIX="$suite/pycache"

for label in baseline1 candidate1; do
    dest="$suite/source_$label"
    mkdir "$dest"
    cp -R "$src/cicecore" "$src/icepack" "$src/configuration" "$src/cice.setup" "$src/cice_setup.py" "$dest/"
    sed -i 's/\r$//' "$dest/cicecore/cicedyn/dynamics/ice_dyn_evp.py" \
        "$dest/cicecore/cicedyn/dynamics/ice_transport_remap.py"
done

cat > "$suite/changes.patch" <<'CICE_CHANGES'
diff --git a/cicecore/cicedyn/dynamics/ice_dyn_evp.py b/cicecore/cicedyn/dynamics/ice_dyn_evp.py
index f0ffd3d..dc240cc 100644
--- a/cicecore/cicedyn/dynamics/ice_dyn_evp.py
+++ b/cicecore/cicedyn/dynamics/ice_dyn_evp.py
@@ -149,10 +149,73 @@ def stress_combinations(result, grid, shared, iceTmask):
     return jnp.where(iceTmask[..., None], stress_terms, 0.0)
 
 
+def _cyclic_velocity_halo(velocity, bounds, ghost):
+    """Wrap the side strips while preserving the open-edge corners."""
+    ilo, ihi, jlo, jhi = bounds
+    west = velocity[ilo - ghost:ilo].at[:, jlo:jhi + 1].set(
+        velocity[ihi - ghost + 1:ihi + 1, jlo:jhi + 1])
+    east = velocity[ihi + 1:ihi + ghost + 1].at[:, jlo:jhi + 1].set(
+        velocity[ilo:ilo + ghost, jlo:jhi + 1])
+    return jnp.concatenate((velocity[:ilo - ghost], west, velocity[ilo:ihi + 1],
+                            east, velocity[ihi + ghost + 1:]), axis=0)
+
+
 @partial(jax.jit, static_argnames=("ndte", "halo_config"))
 def evp_subcycles(fields, strength, cdn_ocnU, grid, shared, params,
                   dyn_params, iglob, ndte, halo_config):
-    """Run EVP substeps with a stable compiled function across time steps."""
+    """Omit a contiguous inactive row band when the fixed T and U masks allow it."""
+    bounds, ghost, nx, ew, ns = halo_config
+    ilo, ihi, jlo, jhi = bounds
+    height = jhi - jlo + 1
+    band = height // 2
+
+    def full_grid():
+        return _evp_grid_loop(fields, strength, cdn_ocnU, grid, shared, params,
+                              dyn_params, iglob, ndte, halo_config)
+
+    if ndte < 2 or band + 2 > height or ew != "cyclic" or ns != "open":
+        return full_grid()
+
+    # Both rows at the join must be inactive: stress reads the preceding
+    # U row, and the momentum update reads the following T row.
+    active = jnp.any(shared["iceTmask"] | fields["iceXmask"], axis=0)[jlo:jhi + 1]
+    prefix = jnp.pad(jnp.cumsum(active, dtype=jnp.int32), (1, 0))
+    width = band + 2
+    clear = prefix[width:] == prefix[:-width]
+    changed = ("uvel", "vvel", "strintx", "strinty", "taubx", "tauby") + tuple(
+        f"{stem}_{k}" for stem in ("stressp", "stressm", "stress12") for k in range(1, 5))
+
+    def compact_grid():
+        start = jlo + jnp.argmax(clear) + 1
+        rows = jnp.arange(strength.shape[1] - band)
+        rows = jnp.where(rows < start, rows, rows + band)
+
+        def pack(array):
+            return array[:, rows]
+
+        updates = _evp_grid_loop(
+            jax.tree.map(pack, fields), pack(strength), pack(cdn_ocnU),
+            jax.tree.map(pack, grid), jax.tree.map(pack, shared), params,
+            dyn_params, iglob, ndte, ((ilo, ihi, jlo, jhi - band), ghost, nx, ew, ns))
+        result = {}
+        for name in changed:
+            initial = fields[name]
+            if name in ("uvel", "vvel"):
+                # On omitted rows only the periodic velocity halo can change.
+                initial = _cyclic_velocity_halo(initial, bounds, ghost)
+            result[name] = initial.at[:, rows].set(updates[name], unique_indices=True)
+        return result
+
+    def dense_updates():
+        result = full_grid()
+        return {name: result[name] for name in changed}
+
+    return {**fields, **jax.lax.cond(jnp.any(clear), compact_grid, dense_updates)}
+
+
+def _evp_grid_loop(fields, strength, cdn_ocnU, grid, shared, params,
+                   dyn_params, iglob, ndte, halo_config):
+    """Advance the complete supplied grid with its local physical bounds."""
     bounds, ghost, nx, ew, ns = halo_config
     halo_static = {
         "ice_domain_size": {
@@ -170,16 +233,7 @@ def evp_subcycles(fields, strength, cdn_ocnU, grid, shared, params,
             grid["uarear"], current["iceXmask"], params, dyn_params)
         for name in ("uvel", "vvel"):
             if ew.strip() == "cyclic" and ns.strip() == "open":
-                # Only the two side strips change. Preserve the open-edge corners.
-                ilo, ihi, jlo, jhi = bounds
-                velocity = updated[name]
-                west = velocity[ilo - ghost:ilo].at[:, jlo:jhi + 1].set(
-                    velocity[ihi - ghost + 1:ihi + 1, jlo:jhi + 1])
-                east = velocity[ihi + 1:ihi + ghost + 1].at[:, jlo:jhi + 1].set(
-                    velocity[ilo:ilo + ghost, jlo:jhi + 1])
-                updated[name] = jnp.concatenate((
-                    velocity[:ilo - ghost], west, velocity[ilo:ihi + 1],
-                    east, velocity[ihi + ghost + 1:]), axis=0)
+                updated[name] = _cyclic_velocity_halo(updated[name], bounds, ghost)
             else:
                 updated[name] = ice_halo_update_jax(
                     updated[name], "U", "vector", halo_static, iglob)
diff --git a/cicecore/cicedyn/dynamics/ice_transport_remap.py b/cicecore/cicedyn/dynamics/ice_transport_remap.py
index b8277c1..36498e3 100644
--- a/cicecore/cicedyn/dynamics/ice_transport_remap.py
+++ b/cicecore/cicedyn/dynamics/ice_transport_remap.py
@@ -334,17 +334,16 @@ def construct_fields(mm, tm, hm, tracer_type, depend, has_dependents,
     myav = jnp.where(mmask > 0.0, my * (1.0 / 12.0) / safe_mm, 0.0)
     if tm is None:
         return mc, mx, my, None, None, None
-    parents = jnp.asarray(depend, dtype=jnp.int32) - 1
-
-    def reconstruct(nt, carry, kind, has_children):
-        tc, tx, ty, mtxav, mtyav = carry
+    # Layout and parent indices are fixed at trace time. Keep parent moments
+    # as individual grid fields instead of carrying two full tracer buffers.
+    zero = jnp.zeros_like(mm, dtype=tm.dtype)
+    tc, tx, ty, mtxav, mtyav = ([zero] * tm.shape[-1] for _ in range(5))
+    for nt, (kind, has_children) in enumerate(zip(tracer_type, has_dependents)):
         field = tm[..., nt]
-
-        def independent_tracer(_):
+        if kind == 1:
             gx, gy = limited_gradient(field, mmask, mxav, myav, bounds, nghost)
             center = jnp.where(mmask > 0.0, field - gx * mxav - gy * myav, 0.0)
-
-            def parent_moments(_):
+            if has_children:
                 tracer_mask = mmask * (jnp.abs(field) > puny)
                 safe_product = jnp.where(tracer_mask > 0.0, mm * field, 1.0)
                 reciprocal = 1.0 / safe_product
@@ -352,38 +351,25 @@ def construct_fields(mm, tm, hm, tracer_type, depend, has_dependents,
                                      (mc * gx + mx * center) * (1.0 / 12.0) * reciprocal, 0.0)
                 center_y = jnp.where(tracer_mask > 0.0,
                                      (mc * gy + my * center) * (1.0 / 12.0) * reciprocal, 0.0)
-                return center_x, center_y
-
-            center_x, center_y = parent_moments(None) if has_children else (zeros, zeros)
-            return center, gx, gy, center_x, center_y
-
-        def dependent_tracer(_):
-            parent = parents[nt]
+                mtxav[nt] = center_x.astype(tm.dtype)
+                mtyav[nt] = center_y.astype(tm.dtype)
+        elif kind == 2:
+            parent = depend[nt] - 1
             tracer_mask = mmask * (jnp.abs(tm[..., parent]) > puny)
             gx, gy = limited_gradient(field, tracer_mask,
-                                      mtxav[..., parent], mtyav[..., parent], bounds, nghost)
+                                      mtxav[parent], mtyav[parent], bounds, nghost)
             center = jnp.where(mmask > 0.0,
-                               field - gx * mtxav[..., parent] - gy * mtyav[..., parent], 0.0)
-            return center, gx, gy, zeros, zeros
-
-        def twice_dependent_tracer(_):
+                               field - gx * mtxav[parent] - gy * mtyav[parent], 0.0)
+        elif kind == 3:
             center = jnp.where(mmask > 0.0, field, 0.0)
-            return center, zeros, zeros, zeros, zeros
-
-        values = (independent_tracer, dependent_tracer, twice_dependent_tracer)[kind - 1](None)
-        return tuple(array.at[..., nt].set(value)
-                     for array, value in zip(carry, values))
-
-    # Compile one branch per contiguous layout run; parents still precede children.
-    carry = tuple(jnp.zeros_like(tm) for _ in range(5))
-    layout = tuple(zip(tracer_type, has_dependents))
-    for (kind, has_children), group in groupby(range(len(layout)), key=layout.__getitem__):
-        indices = tuple(group)
-        carry = jax.lax.fori_loop(
-            indices[0], indices[-1] + 1,
-            partial(reconstruct, kind=kind, has_children=has_children), carry, unroll=4)
-    tc, tx, ty, _, _ = carry
-    return mc, mx, my, tc, tx, ty
+            gx = gy = zero
+        else:
+            raise ValueError("unknown remap tracer type: " + str(kind))
+        tc[nt], tx[nt], ty[nt] = (x.astype(tm.dtype) for x in (center, gx, gy))
+    if not tc:
+        empty = jnp.zeros_like(tm)
+        return mc, mx, my, empty, empty, empty
+    return mc, mx, my, jnp.stack(tc, axis=-1), jnp.stack(tx, axis=-1), jnp.stack(ty, axis=-1)
 
 
 def departure_points(uvel, vvel, dxu, dyu, HTN, HTE, dt, bounds, nghost):
CICE_CHANGES
if patch --batch --forward --fuzz=0 --dry-run -d "$suite/source_candidate1" -p1 < "$suite/changes.patch" >/dev/null; then
    patch --batch --forward --fuzz=0 -d "$suite/source_candidate1" -p1 < "$suite/changes.patch"
else
    # An OPT-019 checkout already contains the candidate. Reconstruct OPT-018 in its own copy.
    patch --force --reverse --fuzz=0 --dry-run -d "$suite/source_baseline1" -p1 < "$suite/changes.patch"
    patch --force --reverse --fuzz=0 -d "$suite/source_baseline1" -p1 < "$suite/changes.patch"
fi

# Run both five-day cases.
for label in baseline1 candidate1; do
    "$python_bin" "$suite/source_$label/cice.setup" -c "$suite/$label" -g gx1 \
        -s run5day,yi2008 --inputdata "$input"
    "$python_bin" -u "$suite/$label/run.py" --profile --profile-steps 30 30 --gpu-sample \
        --timing-window 31 60 --therm1-batch-size 4096 --therm1-background-group-size 4 \
        --radiation-batch-size 16384 --therm2-rebin-guard 2>&1 | tee "$suite/$label.console"
done
"$python_bin" "$src/configuration/scripts/benchmark_gpu/compare_therm1.py" "$suite"
"$python_bin" - "$suite" "$src" <<'CICE_TRACE'
"""Summarize the EVP and remap compiled entries for the profiled step."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

suite = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path(sys.argv[2]) / "configuration/scripts/benchmark_gpu"))
from summarize_dispatch_trace import correlation, summarize_module

for label in ("baseline1", "candidate1"):
    profile, = (suite / label / "profiles").iterdir()
    trace, = profile.glob("plugins/profile/*/*.trace.json.gz")
    with gzip.open(trace, "rt") as file:
        events = [e for e in json.load(file)["traceEvents"] if e.get("name")]
    pids = {e["pid"] for e in events if e["name"] == "process_name"
            and "/device:GPU:" in e.get("args", {}).get("name", "")}
    intervals = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    gpu = sorted((e for e in intervals if e["pid"] in pids), key=lambda e: e["ts"])
    host = [e for e in intervals if e["pid"] not in pids]
    calls = defaultdict(list)
    for event in host:
        if correlation(event) is not None and event["name"].startswith("cu"):
            calls[correlation(event)].append(event)
    entries = {}
    for name in ("_evp_bgrid_compiled", "_transport_remap"):
        s = summarize_module(name, host, gpu, calls)
        entries[name] = dict(
            graphs=s["cuda_graph_launches_in_host_scope"],
            standalone_kernel_ids=s["standalone_kernel_correlation_ids"],
            kernels=sum(scope.get("kernel", {}).get("events", 0) for scope in s["scopes"].values()),
            gpu_active_ms=s["gpu_active_ms"], gap_ms=s["gpu_gap_ms"])
    stages = defaultdict(list)
    with (profile / "timing/stages.csv").open() as file:
        for row in csv.DictReader(file):
            if 3 <= int(row["step"]) <= 7 and row["stage"] in (
                    "physics.horizontal", "physics.horizontal.evp", "physics.horizontal.transport",
                    "physics.horizontal.stress", "physics.horizontal.momentum"):
                stages[row["stage"]].append(1000 * float(row["execution_seconds"]))
    result = dict(step30=entries, stage_ms_steps3_7={k: mean(v) for k, v in stages.items()})
    (suite / (label + "_modules.json")).write_text(json.dumps(result, indent=2))
    print(label, result)
CICE_TRACE
