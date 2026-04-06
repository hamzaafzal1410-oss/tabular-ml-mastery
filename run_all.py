from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(command: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(command)}")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    run_step([sys.executable, "src/train_baseline.py"])
    run_step([sys.executable, "src/leakage_hunt.py"])
    run_step([sys.executable, "src/train_xgboost.py"])
    run_step([sys.executable, "src/evaluate.py"])
    print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()
