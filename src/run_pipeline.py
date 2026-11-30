"""Single-command orchestration for the complete hybrid pipeline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from eda import analyze
from stage1_predict import run_stage1, set_seeds
from stage2_optimize import run_stage2
from stage3_simulate import run_stage3

SEED = 42
PACKAGES = [
    "numpy",
    "pandas",
    "openpyxl",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "qiskit",
    "qiskit-aer",
]


def environment_report() -> dict:
    return {
        "seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: importlib.metadata.version(package) for package in PACKAGES
        },
        "seed_controls": {
            "python_random": SEED,
            "numpy": SEED,
            "scikit_learn": SEED,
            "qiskit_algorithm_globals_if_installed": SEED,
            "qiskit_transpiler": SEED,
            "aer_simulator": SEED,
            "pytorch_if_installed": SEED,
            "monte_carlo": SEED,
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    local_workbook = root / "bank_campaign_participant_release.xlsx"
    default_workbook = (
        local_workbook if local_workbook.exists() else root.parent / local_workbook.name
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=default_workbook)
    parser.add_argument("--output-dir", type=Path, default=root)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_seeds(SEED)

    (output / "environment.json").write_text(
        json.dumps(environment_report(), indent=2) + "\n", encoding="utf-8"
    )
    (output / "eda_results.json").write_text(
        json.dumps(analyze(args.workbook), indent=2) + "\n", encoding="utf-8"
    )
    run_stage1(
        args.workbook,
        output / "stage1_results.csv",
        output / "stage1_metrics.json",
    )
    run_stage2(
        args.workbook,
        output / "stage1_results.csv",
        output / "stage2_results.json",
    )
    run_stage3(output / "stage2_results.json", output / "stage3_results.json")
    print(f"Pipeline completed. Results written to {output}")


if __name__ == "__main__":
    main()
