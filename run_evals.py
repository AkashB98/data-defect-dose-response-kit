#!/usr/bin/env python3
"""Run the golden evals (evals/run_evals.py) from the repo root."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    raise SystemExit(subprocess.call(
        [sys.executable, str(Path(__file__).parent / "evals" / "run_evals.py")]))
