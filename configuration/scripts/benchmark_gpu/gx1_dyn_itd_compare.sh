#!/usr/bin/env bash
# Create isolated baseline and candidate sources from the uploaded checkout.
set -euo pipefail
root=$PWD
suite=${1:?Provide a fresh suite directory}
input=$(realpath "${2:?Provide the input root containing CICE_data}")
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
test -f cice.setup
test -d "$input/CICE_data"
mkdir "$suite"
suite=$(realpath "$suite")
python_bin=${PYTHON:-python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$suite/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export PYTHONPYCACHEPREFIX="$suite/pycache"

# Both cases share the same uploaded source, except for the benchmarked changes.
for label in baseline1 candidate1; do
    source_dir="$suite/source_$label"
    mkdir "$source_dir"
    cp -R cicecore icepack cice.setup cice_setup.py "$source_dir/"
    cp -R configuration "$source_dir/"
    sed -i 's/\r$//' "$source_dir/cicecore/cicedyn/dynamics/ice_dyn_evp.py" \
        "$source_dir/icepack/columnphysics/icepack_itd.py" "$source_dir/cicecore/cicedyn/general/ice_step_mod.py"
done

cat > "$suite/changes.patch" <<'CICE_CHANGES'
diff --git a/cicecore/cicedyn/dynamics/ice_dyn_evp.py b/cicecore/cicedyn/dynamics/ice_dyn_evp.py
index 7fc41c7..f0ffd3d 100644
--- a/cicecore/cicedyn/dynamics/ice_dyn_evp.py
+++ b/cicecore/cicedyn/dynamics/ice_dyn_evp.py
@@ -169,8 +169,20 @@ def evp_subcycles(fields, strength, cdn_ocnU, grid, shared, params,
             stress_fields, stress_terms, cdn_ocnU,
             grid["uarear"], current["iceXmask"], params, dyn_params)
         for name in ("uvel", "vvel"):
-            updated[name] = ice_halo_update_jax(
-                updated[name], "U", "vector", halo_static, iglob)
+            if ew.strip() == "cyclic" and ns.strip() == "open":
+                # Only the two side strips change. Preserve the open-edge corners.
+                ilo, ihi, jlo, jhi = bounds
+                velocity = updated[name]
+                west = velocity[ilo - ghost:ilo].at[:, jlo:jhi + 1].set(
+                    velocity[ihi - ghost + 1:ihi + 1, jlo:jhi + 1])
+                east = velocity[ihi + 1:ihi + ghost + 1].at[:, jlo:jhi + 1].set(
+                    velocity[ilo:ilo + ghost, jlo:jhi + 1])
+                updated[name] = jnp.concatenate((
+                    velocity[:ilo - ghost], west, velocity[ilo:ihi + 1],
+                    east, velocity[ihi + ghost + 1:]), axis=0)
+            else:
+                updated[name] = ice_halo_update_jax(
+                    updated[name], "U", "vector", halo_static, iglob)
         return updated
 
     return jax.lax.fori_loop(0, ndte, momentum_substep, fields, unroll=4)
diff --git a/cicecore/cicedyn/general/ice_step_mod.py b/cicecore/cicedyn/general/ice_step_mod.py
index 61da0f6..bbe0d0d 100644
--- a/cicecore/cicedyn/general/ice_step_mod.py
+++ b/cicecore/cicedyn/general/ice_step_mod.py
@@ -1347,6 +1347,7 @@ def _ridge_columns_compiled(fields, dt, ndtd, hin_max, parameters, config):
     axis_name = "ridge_cells" if options.get("ridge_batch_stop", False) else None
     if axis_name is not None:
         options["ridge_axis_name"] = axis_name
+        options["rebin_axis_name"] = axis_name
     return jax.vmap(lambda cell: icepack_step_ridge(
         dt, ndtd, hin_max, cell, layout, flags, options, parameters,
         flags.get("bio_index", ())), axis_name=axis_name)(fields)
diff --git a/icepack/columnphysics/icepack_itd.py b/icepack/columnphysics/icepack_itd.py
index e69f994..453ebb0 100644
--- a/icepack/columnphysics/icepack_itd.py
+++ b/icepack/columnphysics/icepack_itd.py
@@ -420,7 +420,7 @@ def _icepack_aggregate_jax(aicen, trcrn, vicen, vsnon, Tf,
 
 def shift_ice_jax(aicen, trcrn, vicen, vsnon, hicen,
                   donor, daice, dvice, Tf, layout, flags, options, parameters,
-                  static_tracers=False):
+                  static_tracers=False, active_boundary=None):
     """Transfer partial category area, ice volume, snow, and tracers."""
     ncat = aicen.shape[0]
     ntrcr = trcrn.shape[0]
@@ -490,7 +490,9 @@ def shift_ice_jax(aicen, trcrn, vicen, vsnon, hicen,
         return daice, dvice, failed
 
     failed = jnp.asarray(False)
-    if ncat > 1:
+    if active_boundary is not None:
+        daice, dvice, failed = check_boundary(active_boundary, (daice, dvice, failed))
+    elif ncat > 1:
         daice, dvice, failed = lax.fori_loop(
             0, ncat - 1, check_boundary, (daice, dvice, failed))
 
@@ -516,7 +518,10 @@ def shift_ice_jax(aicen, trcrn, vicen, vsnon, hicen,
         atrcrn = atrcrn.at[:, nr].add(carried)
         return aicen, vicen, vsnon, atrcrn
 
-    if ncat > 1:
+    if active_boundary is not None:
+        aicen, vicen, vsnon, atrcrn = transfer_boundary(
+            active_boundary, (aicen, vicen, vsnon, atrcrn))
+    elif ncat > 1:
         aicen, vicen, vsnon, atrcrn = lax.fori_loop(
             0, ncat - 1, transfer_boundary, (aicen, vicen, vsnon, atrcrn))
     present = aicen > puny
@@ -630,7 +635,8 @@ def rebin_jax(aicen, trcrn, vicen, vsnon, hin_max, Tf,
             aicen, trcrn, vicen, vsnon, hicen, error = shift_ice_jax(
                 aicen, trcrn, vicen, vsnon, hicen,
                 donors, daice, dvice, Tf,
-                layout, flags, options, parameters, static_tracers=static_tracers)
+                layout, flags, options, parameters, static_tracers=static_tracers,
+                active_boundary=n)
             return aicen, trcrn, vicen, vsnon, hicen, failed | error
 
         def shift_selected(current):
@@ -856,8 +862,7 @@ def _cleanup_itd_jax(dt, hin_max, aicen, trcrn, vicen, vsnon,
                              jnp.where(aice > 0.0, aice, 1.0), 0.0)
 
         def correct_excess_category(n, carry):
-            (aicen, vicen, vsnon, fpond, fresh, fsalt, fhocn,
-             faero_ocn, fiso_ocn, flux_bio) = carry
+            fpond, fresh, fsalt, fhocn, faero_ocn, fiso_ocn, flux_bio = carry
             if bool(flags["tr_pond_topo"]):
                 fpond = fpond - (aicen[n] * trcrn[int(flags["nt_apnd"]), n]
                                  * trcrn[int(flags["nt_hpnd"]), n]
@@ -914,45 +919,37 @@ def _cleanup_itd_jax(dt, hin_max, aicen, trcrn, vicen, vsnon,
                 salinity = parameters["ice_ref_salinity"]
             fsalt = (fsalt + parameters["rhoi"] * vicen[n] * salinity
                      * parameters["p001"] * fraction / dt)
-            aicen = aicen.at[n].set(aicen[n] * (1.0 - fraction))
-            vicen = vicen.at[n].set(vicen[n] * (1.0 - fraction))
-            vsnon = vsnon.at[n].set(vsnon[n] * (1.0 - fraction))
-            return (aicen, vicen, vsnon, fpond, fresh, fsalt, fhocn,
-                    faero_ocn, fiso_ocn, flux_bio)
-
-        (aicen, vicen, vsnon, fpond, fresh, fsalt, fhocn,
-         faero_ocn, fiso_ocn, flux_bio) = lax.fori_loop(
+            return fpond, fresh, fsalt, fhocn, faero_ocn, fiso_ocn, flux_bio
+
+        (fpond, fresh, fsalt, fhocn, faero_ocn, fiso_ocn, flux_bio) = lax.fori_loop(
             0, ncat, correct_excess_category,
-            (aicen, vicen, vsnon, fpond, fresh, fsalt, fhocn,
-             faero_ocn, fiso_ocn, flux_bio), unroll=category_unroll)
+            (fpond, fresh, fsalt, fhocn, faero_ocn, fiso_ocn, flux_bio),
+            unroll=category_unroll)
+        aicen = (aicen * (1.0 - fraction)).astype(aicen.dtype)
+        vicen = (vicen * (1.0 - fraction)).astype(vicen.dtype)
+        vsnon = (vsnon * (1.0 - fraction)).astype(vsnon.dtype)
         # Keep the category-removal increments in aice0, as in Fortran.
         aice = jnp.where(excess, 1.0, aice)
         aice0 = jnp.where(excess, 0.0, aice0)
 
     # CICE also removes an entire snow column if any snow layer has an
     # impossible temperature. The removed snow enters the ocean budgets.
+    snow_layers = slice(int(flags["nt_qsno"]), int(flags["nt_qsno"]) + nslyr)
+    area_present = aicen > puny
+    deep_snow = vsnon / jnp.where(area_present, aicen, 1.0) > parameters["hs_min"]
+    enthalpy = jnp.where(deep_snow, trcrn[snow_layers],
+                         -parameters["rhos"] * parameters["Lfresh"])
+    maximum = jnp.where(
+        deep_snow, -enthalpy * puny * nslyr /
+        jnp.where(vsnon > 0.0, parameters["rhos"] * parameters["cp_ice"] * vsnon, 1.0),
+        puny)
+    temperature = (parameters["Lfresh"] + enthalpy / parameters["rhos"]) / parameters["cp_ice"]
+    invalid_snow = area_present & jnp.any(
+        (temperature < parameters["Tmin"]) | (temperature > maximum), axis=0)
+
     def remove_invalid_snow(n, carry):
-        (trcrn, vsnon, fresh, fhocn, faero_ocn, fiso_ocn, flux_bio) = carry
-        area_present = aicen[n] > puny
-        snow_depth = vsnon[n] / jnp.where(area_present, aicen[n], 1.0)
-        zap_snow = jnp.asarray(False)
-        for k in range(nslyr):
-            enthalpy = trcrn[int(flags["nt_qsno"]) + k, n]
-            deep_snow = snow_depth > parameters["hs_min"]
-            checked_enthalpy = jnp.where(
-                deep_snow, enthalpy,
-                -parameters["rhos"] * parameters["Lfresh"])
-            maximum = jnp.where(
-                deep_snow,
-                -checked_enthalpy * puny * nslyr /
-                jnp.where(vsnon[n] > 0.0,
-                          parameters["rhos"] * parameters["cp_ice"]
-                          * vsnon[n], 1.0), puny)
-            temperature = (parameters["Lfresh"] + checked_enthalpy
-                           / parameters["rhos"]) / parameters["cp_ice"]
-            zap_snow = zap_snow | (area_present
-                                  & ((temperature < parameters["Tmin"])
-                                     | (temperature > maximum)))
+        fresh, fhocn, faero_ocn, fiso_ocn, flux_bio = carry
+        zap_snow = invalid_snow[n]
         if bool(flags["tr_aero"]):
             for it in range(int(flags["n_aero"])):
                 slot = int(flags["nt_aero"]) + 4 * it
@@ -977,17 +974,15 @@ def _cleanup_itd_jax(dt, hin_max, aicen, trcrn, vicen, vsnon,
             slot = int(flags["nt_qsno"]) + k
             fhocn = fhocn + jnp.where(
                 zap_snow, trcrn[slot, n] * vsnon[n] / (nslyr * dt), 0.0)
-            trcrn = trcrn.at[slot, n].set(jnp.where(
-                zap_snow, 0.0, trcrn[slot, n]))
         fresh = fresh + jnp.where(
             zap_snow, parameters["rhos"] * vsnon[n] / dt, 0.0)
-        vsnon = vsnon.at[n].set(jnp.where(zap_snow, 0.0, vsnon[n]))
-        return (trcrn, vsnon, fresh, fhocn, faero_ocn, fiso_ocn, flux_bio)
+        return fresh, fhocn, faero_ocn, fiso_ocn, flux_bio
 
-    (trcrn, vsnon, fresh, fhocn, faero_ocn, fiso_ocn, flux_bio) = lax.fori_loop(
+    (fresh, fhocn, faero_ocn, fiso_ocn, flux_bio) = lax.fori_loop(
         0, ncat, remove_invalid_snow,
-        (trcrn, vsnon, fresh, fhocn, faero_ocn, fiso_ocn, flux_bio),
-        unroll=category_unroll)
+        (fresh, fhocn, faero_ocn, fiso_ocn, flux_bio), unroll=category_unroll)
+    trcrn = trcrn.at[snow_layers].set(jnp.where(invalid_snow, 0.0, trcrn[snow_layers]))
+    vsnon = jnp.where(invalid_snow, 0.0, vsnon)
     result = (aicen, trcrn, vicen, vsnon, aice0, aice,
               first_ice, fpond, fresh, fsalt, fhocn,
               faero_ocn, fiso_ocn, flux_bio, failed)
CICE_CHANGES
if patch --batch --forward --fuzz=0 --dry-run -d "$suite/source_candidate1" -p1 < "$suite/changes.patch" >/dev/null; then
    patch --batch --forward --fuzz=0 -d "$suite/source_candidate1" -p1 < "$suite/changes.patch"
else
    patch --force -R --fuzz=0 -d "$suite/source_baseline1" -p1 < "$suite/changes.patch"
fi
for label in baseline1 candidate1; do
    "$python_bin" "$suite/source_$label/cice.setup" -c "$suite/$label" -g gx1 \
        -s run5day,yi2008 --inputdata "$input"
    "$python_bin" -u "$suite/$label/run.py" --profile --profile-steps 30 30 --gpu-sample \
        --timing-window 31 60 --therm1-batch-size 4096 --therm1-background-group-size 4 \
        --radiation-batch-size 16384 --therm2-rebin-guard 2>&1 | tee "$suite/$label.console"
done
"$python_bin" "$root/configuration/scripts/benchmark_gpu/compare_therm1.py" "$suite"

"$python_bin" - "$suite" baseline1 candidate1 <<'CICE_TRACE'
"""Summarize the three modified compiled entries for the profiled step."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

suite = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path.cwd() / "configuration/scripts/benchmark_gpu"))
from summarize_dispatch_trace import correlation, summarize_module

for label in sys.argv[2:]:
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
    for name in ("_evp_bgrid_compiled", "_therm2_columns_compiled", "_ridge_columns_compiled"):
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
                    "physics.therm2", "physics.ridge"):
                stages[row["stage"]].append(1000 * float(row["execution_seconds"]))
    result = dict(step30=entries, stage_ms_steps3_7={k: mean(v) for k, v in stages.items()})
    (suite / (label + "_modules.json")).write_text(json.dumps(result, indent=2))
    print(label, result)
CICE_TRACE
