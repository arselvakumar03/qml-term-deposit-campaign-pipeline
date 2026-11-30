"""Leakage-safe exploratory analysis for Stage 1 training and Stage 2 operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TRAIN_SHEET = "Stage1_Train"
STAGE2_SHEET = "Stage2_Data"


def default_workbook() -> Path:
    root = Path(__file__).resolve().parents[1]
    local = root / "bank_campaign_participant_release.xlsx"
    return local if local.exists() else root.parent / local.name


def analyze(workbook: Path) -> dict:
    train = pd.read_excel(workbook, sheet_name=TRAIN_SHEET)
    stage2 = pd.read_excel(workbook, sheet_name=STAGE2_SHEET)

    target_counts = train["y"].value_counts().to_dict()
    feature_frame = train.drop(columns=["customer_id", "y"])
    categorical = feature_frame.select_dtypes(include=["object", "string"]).columns.tolist()
    numerical = feature_frame.select_dtypes(include=[np.number]).columns.tolist()

    rng = np.random.default_rng(SEED)
    sampled_indices = np.vstack(
        [rng.choice(len(stage2), size=6, replace=False) for _ in range(100_000)]
    )
    costs = stage2["contact_cost"].to_numpy()[sampled_indices].sum(axis=1)
    capacities = stage2["capacity_units"].to_numpy()[sampled_indices].sum(axis=1)
    feasible = (costs <= 25) & (capacities <= 22)

    return {
        "seed": SEED,
        "stage1_train": {
            "rows": int(len(train)),
            "columns": int(train.shape[1]),
            "target_counts": {str(k): int(v) for k, v in target_counts.items()},
            "positive_rate": float((train["y"] == "yes").mean()),
            "categorical_features": categorical,
            "numerical_features": numerical,
            "missing_values": int(train.isna().sum().sum()),
            "never_contacted_count": int((train["pdays"] == -1).sum()),
            "never_contacted_rate": float((train["pdays"] == -1).mean()),
        },
        "stage2_data": {
            "rows": int(len(stage2)),
            "contact_cost_range": [
                int(stage2["contact_cost"].min()),
                int(stage2["contact_cost"].max()),
            ],
            "capacity_units_range": [
                int(stage2["capacity_units"].min()),
                int(stage2["capacity_units"].max()),
            ],
            "six_customer_cost_min_possible": int(
                stage2["contact_cost"].nsmallest(6).sum()
            ),
            "six_customer_cost_max_possible": int(
                stage2["contact_cost"].nlargest(6).sum()
            ),
            "six_customer_capacity_min_possible": int(
                stage2["capacity_units"].nsmallest(6).sum()
            ),
            "six_customer_capacity_max_possible": int(
                stage2["capacity_units"].nlargest(6).sum()
            ),
            "monte_carlo_six_subset_feasible_rate": float(feasible.mean()),
            "monte_carlo_samples": int(len(feasible)),
            "budget_limit": 25,
            "capacity_limit": 22,
        },
        "leakage_guard": "Stage1_Test was not loaded by this module.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=default_workbook())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = analyze(args.workbook)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
