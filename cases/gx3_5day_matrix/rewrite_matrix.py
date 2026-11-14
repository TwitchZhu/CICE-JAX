"""One-off, AST-guided replacement of matrix scatter assignments by scalar lists."""
import ast
from pathlib import Path

path = Path("icepack/columnphysics/icepack_therm_mushy.py")
source = path.read_text()
lines = source.splitlines(keepends=True)
offsets = [0]
for line in lines:
    offsets.append(offsets[-1] + len(line))
edits = []
for function in ast.parse(source).body:
    if not isinstance(function, ast.FunctionDef) or not function.name.startswith("matrix_elements_"):
        continue
    size = {"matrix_elements_nosnow_melt": "nilyr",
            "matrix_elements_nosnow_cold": "nilyr + 1",
            "matrix_elements_snow_melt": "nilyr + nslyr",
            "matrix_elements_snow_cold": "nilyr + nslyr + 1"}[function.name]
    for statement in ast.walk(function):
        replacement = None
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
            name = statement.targets[0].id
            value = statement.value
            if name not in ("An", "Ap", "As", "b") or not isinstance(value, ast.Call):
                continue
            if isinstance(value.func, ast.Attribute) and value.func.attr in ("zeros", "zeros_like"):
                replacement = f'{name} = [jnp.zeros((), dtype=zqin0.dtype)] * ({size})'
            elif isinstance(value.func, ast.Attribute) and value.func.attr in ("set", "add"):
                index = ast.get_source_segment(source, value.func.value.slice)
                expr = ast.get_source_segment(source, value.args[0])
                if value.func.attr == "add":
                    expr = f"{name}[{index}] + {expr}"
                replacement = f"{name}[{index}] = jnp.asarray({expr}, dtype=zqin0.dtype)"
        elif isinstance(statement, ast.Return):
            replacement = "return tuple(jnp.stack(values) for values in (An, Ap, As, b))"
        if replacement is not None:
            start = offsets[statement.lineno-1] + statement.col_offset
            end = offsets[statement.end_lineno-1] + statement.end_col_offset
            edits.append((start, end, replacement))
for start, end, replacement in sorted(edits, reverse=True):
    source = source[:start] + replacement + source[end:]
path.write_text(source)
print("Replaced", len(edits), "matrix statements")
