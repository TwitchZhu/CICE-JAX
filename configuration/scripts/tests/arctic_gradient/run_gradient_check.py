"""Run or resume the Arctic effective-thickness gradient experiment."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ["JAX_ENABLE_X64"] = "true"
if "--xla_gpu_enable_command_buffer=" not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer=").strip()

import jax
import jax.numpy as jnp
import jaxlib

from gx1_model import AMPLITUDES, GX1Model, ONE_SIDED


def export_results(db, output):
    query = db.execute("SELECT * FROM comparisons ORDER BY field, direction, h DESC")
    with (output / "directions.tmp").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([col[0] for col in query.description])
        writer.writerows(query)
    (output / "directions.tmp").replace(output / "directions.csv")
    with (output / "summary.tmp").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("field", "h", "completed", "resolved", "unresolved", "invalid_ad",
                         "failed", "p25_pct", "median_pct", "p75_pct", "mean_pct", "sign_match_pct"))
        for field, amplitudes in AMPLITUDES.items():
            for h in amplitudes:
                rows = db.execute("SELECT status,relative_pct,sign_match FROM comparisons "
                                  "WHERE field=? AND h=?", (field, h)).fetchall()
                counts = {status: sum(r[0] == status for r in rows)
                          for status in ("resolved", "unresolved", "invalid_ad", "failed")}
                valid = [r for r in rows if r[0] == "resolved"]
                stats = [""] * 5
                if valid:
                    errors = [r[1] for r in valid]
                    stats = [*np.percentile(errors, [25, 50, 75]), np.mean(errors),
                             100 * np.mean([r[2] for r in valid])]
                writer.writerow([field, h, len(rows), *counts.values(), *stats])
    (output / "summary.tmp").replace(output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="January 2005 case created by cice.setup")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Report masked gradient statistics after the baseline adjoint")
    args = parser.parse_args()
    os.chdir(args.case)
    output = Path("arctic_gradient")
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if jax.default_backend() != "gpu" or not jax.config.x64_enabled:
            raise RuntimeError("Expected CUDA and JAX double precision")
        print(f"Device: {jax.devices()[0]} | Output: {output.resolve()}", flush=True)
        model = GX1Model(grid_name=json.loads(Path("case.json").read_text())["grid"])

        # Refuse to mix trajectories across changed source, inputs or runtimes.
        digest = hashlib.sha256(Path("ice_in").read_bytes())
        for folder in (ROOT / "cicecore", ROOT / "icepack", Path(__file__).resolve().parent):
            for path in sorted(folder.rglob("*.py")):
                digest.update(path.relative_to(ROOT).as_posix().encode())
                digest.update(path.read_bytes())
        for value in jax.tree.leaves(model.base):
            arr = np.asarray(value)
            digest.update(str((arr.shape, arr.dtype)).encode())
            digest.update(np.ascontiguousarray(arr).tobytes())
        for weather in model.weather:
            digest.update(memoryview(np.ascontiguousarray(weather)).cast("B"))
        metadata = dict(sha256=digest.hexdigest(), seed=20050101, directions_per_field=500,
                        backend=jax.devices()[0].device_kind, jax=jax.__version__, jaxlib=jaxlib.__version__,
                        python=sys.version.split()[0], numpy=np.__version__, batches=model.batches,
                        xla_flags=os.environ["XLA_FLAGS"],
                        valid_elements={k: int(v.sum()) for k, v in model.masks.items()})
        manifest = output / "experiment.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            raise ValueError("Experiment inputs or source changed. Use a new case directory.")
        temp_manifest = output / "experiment.tmp"
        temp_manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        temp_manifest.replace(manifest)

        baseline = output / "baseline.npz"
        if not baseline.exists():
            value, grads = model.baseline_gradient(output)
            with (output / "baseline.tmp").open("wb") as stream:
                np.savez(stream, J0=value, **grads)
            (output / "baseline.tmp").replace(baseline)
        with np.load(baseline) as record:
            value = float(record["J0"])
            gradients = {name: record[name][mask] for name, mask in model.masks.items()}
        print(f"J0={value:.16g} m; nonfinite AD components on each control mask: "
              f"{ {k: int((~np.isfinite(v)).sum()) for k, v in gradients.items()} }", flush=True)
        if args.baseline_only:
            counts = {}
            for name, g in gradients.items():
                finite = np.isfinite(g)
                counts[name] = dict(valid=g.size, nan=int(np.isnan(g).sum()), inf=int(np.isinf(g).sum()),
                                    finite=int(finite.sum()), finite_nonzero=int((finite & (g != 0)).sum()))
            report = dict(steps=model.steps, J0_m=value, controls=counts)
            temp = output / "baseline_summary.tmp"
            temp.write_text(json.dumps(report, indent=2) + "\n")
            temp.replace(output / "baseline_summary.json")
            print(json.dumps(report, indent=2), flush=True)
            return

        db = sqlite3.connect(output / "results.sqlite")
        db.execute("""CREATE TABLE IF NOT EXISTS comparisons
                   (field TEXT, direction INTEGER, h REAL, valid_elements INTEGER,
                    j_plus REAL, j_minus REAL, d_ad REAL, d_fd REAL, abs_diff REAL,
                    relative_pct REAL, sign_match INTEGER, status TEXT, failed_plus_step INTEGER,
                    failed_minus_step INTEGER, PRIMARY KEY(field, direction, h))""")
        try:
            completed = set(db.execute("SELECT field, direction, h FROM comparisons"))
            for field_index, (name, amplitudes) in enumerate(AMPLITUDES.items()):
                mask = model.masks[name]
                size = int(mask.sum())
                for direction in range(1, 501):
                    pending = [h for h in amplitudes if (name, direction, h) not in completed]
                    if not pending:
                        continue
                    rng = np.random.default_rng([metadata["seed"], field_index, direction])
                    while True:
                        z = rng.standard_normal(size)
                        z /= np.sqrt(np.mean(z * z))
                        if np.max(np.abs(z)) <= 8:
                            break
                    if name in ONE_SIDED:
                        z = np.abs(z)
                    ad = float(np.dot(gradients[name], z))
                    full = np.zeros(mask.shape)
                    full[mask] = z
                    v = jnp.asarray(full)
                    for h in pending:
                        plus, fail_plus = model.forecast({**model.zeros, name: h * v})
                        minus, fail_minus = value, 0
                        denominator = h
                        if name not in ONE_SIDED:
                            minus, fail_minus = model.forecast({**model.zeros, name: -h * v})
                            denominator = 2 * h
                        fd = (plus - minus) / denominator
                        relative = sign = None
                        if fail_plus or fail_minus:
                            status = "failed"
                        elif not np.isfinite(ad):
                            status = "invalid_ad"
                        elif abs(plus - minus) <= 10 * (abs(np.spacing(plus)) + abs(np.spacing(minus))):
                            status = "unresolved"
                        else:
                            status = "resolved"
                            relative = 100 * abs(ad - fd) / abs(fd)
                            sign = int(np.sign(ad) == np.sign(fd))
                        with db:
                            db.execute("INSERT INTO comparisons VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                       (name, direction, h, size, plus, minus, ad, fd, abs(ad - fd),
                                        relative, sign, status, fail_plus, fail_minus))
                        print(f"{name} {direction}/500 h={h:g} AD={ad:.8g} FD={fd:.8g} {status}", flush=True)
                    if direction == 1 or direction % 10 == 0:
                        export_results(db, output)
        finally:
            export_results(db, output)
            db.close()


if __name__ == "__main__":
    main()
