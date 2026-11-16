"""Verify that the comment translation preserves executable Python syntax."""
import ast
import json
from pathlib import Path
import subprocess

experiment = Path("cases/gx3_5day_opt011")
before = ast.parse((experiment / "runmod_before.txt").read_text(encoding="utf-8"))
revision = "0ce6785"
after = ast.parse(subprocess.check_output([
    "git", "show", revision + ":cicecore/drivers/standalone/cice/CICE_RunMod.py"], text=True))
for tree in (before, after):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is not None:
                node.body.pop(0)
assert ast.dump(before) == ast.dump(after), "Executable syntax changed"
result = {"executable_ast_unchanged": True,
          "translation_commit": revision,
          "file": "cicecore/drivers/standalone/cice/CICE_RunMod.py"}
(experiment / "comments_check.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
