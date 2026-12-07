"""Compatibility entry point for previously submitted Jinsi Slurm scripts."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("ECT") / "jinsi_ect_fields.py"), run_name="__main__")
