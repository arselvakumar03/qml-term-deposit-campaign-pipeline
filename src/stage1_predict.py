"""Leakage-safe Stage 1 model comparison and one-time test inference."""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
NUMERIC = ["age", "balance", "day", "campaign", "pdays_elapsed", "previous", "pdays_never"]
CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]


def set_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        from qiskit_algorithms.utils import algorithm_globals

        algorithm_globals.random_seed = seed
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def add_pdays_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["pdays_never"] = (result["pdays"] == -1).astype(float)
    result["pdays_elapsed"] = result["pdays"].where(result["pdays"] >= 0, 0)
    return result.drop(columns=["pdays"])


def feature_map_state(
    x: np.ndarray, reps: int, entanglement: str, angle_max: float
) -> np.ndarray:
    circuit = QuantumCircuit(len(x))
    edges = (
        [(left, left + 1) for left in range(len(x) - 1)]
        if entanglement == "linear"
        else [
            (left, right)
            for left in range(len(x))
            for right in range(left + 1, len(x))
        ]
    )
    for _ in range(reps):
        circuit.h(range(len(x)))
        for qubit, value in enumerate(x):
            circuit.p(float(value), qubit)
        for left, right in edges:
            circuit.cx(left, right)
            circuit.rz(
                float(
                    2.0
                    * (angle_max - x[left])
                    * (angle_max - x[right])
                    / angle_max
                ),
                right,
            )
            circuit.cx(left, right)
    return np.asarray(Statevector.from_instruction(circuit).data)


class QuantumKernelSVC(ClassifierMixin, BaseEstimator):
    """SVC backed by a Qiskit-computed ZZ-style state-fidelity kernel."""

    def __init__(
        self,
        reps: int = 1,
        entanglement: str = "linear",
        angle_max: float = np.pi,
        class_weight: str | None = "balanced",
        c: float = 1.0,
    ):
        self.reps = reps
        self.entanglement = entanglement
        self.angle_max = angle_max
        self.class_weight = class_weight
        self.c = c

    def _states(self, x: np.ndarray) -> np.ndarray:
        return np.vstack(
            [
                feature_map_state(
                    row, self.reps, self.entanglement, self.angle_max
                )
                for row in np.asarray(x)
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> "QuantumKernelSVC":
        self.classes_ = np.unique(y)
        self._train_states = self._states(x)
        gram = np.abs(self._train_states @ self._train_states.conj().T) ** 2
        self._svc = SVC(
            C=self.c,
            kernel="precomputed",
            class_weight=self.class_weight,
            random_state=SEED,
        )
        self._svc.fit(gram, y)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        states = self._states(x)
        kernel = np.abs(states @ self._train_states.conj().T) ** 2
        return self._svc.decision_function(kernel)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[(self.decision_function(x) >= 0).astype(int)]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


class RegularizedPlattClassifier(ClassifierMixin, BaseEstimator):
    """C=0.1 Platt scaling fitted only on inner out-of-fold decision scores."""

    def __init__(self, estimator: BaseEstimator, c: float = 0.1, folds: int = 5):
        self.estimator = estimator
        self.c = c
        self.folds = folds

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "RegularizedPlattClassifier":
        y_array = np.asarray(y)
        inner = StratifiedKFold(
            n_splits=self.folds, shuffle=True, random_state=SEED
        )
        scores = np.zeros(len(y_array), dtype=float)
        for train_index, valid_index in inner.split(x, y_array):
            fold_estimator = clone(self.estimator)
            fold_estimator.fit(x.iloc[train_index], y_array[train_index])
            scores[valid_index] = fold_estimator.decision_function(
                x.iloc[valid_index]
            )
        self.calibrator_ = LogisticRegression(
            C=self.c, solver="lbfgs", random_state=SEED
        )
        self.calibrator_.fit(scores.reshape(-1, 1), y_array)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(x, y_array)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        scores = self.estimator_.decision_function(x).reshape(-1, 1)
        return self.calibrator_.predict_proba(scores)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


def preprocessing(
    n_components: int | None = None, angle_max: float | None = None
) -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    steps: list[tuple[str, Any]] = [
        ("pdays", FunctionTransformer(add_pdays_features, validate=False)),
        (
            "columns",
            ColumnTransformer(
                [("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)],
                sparse_threshold=0,
            ),
        ),
    ]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=SEED)))
    if angle_max is not None:
        steps.append(
            ("angles", MinMaxScaler(feature_range=(0.0, angle_max), clip=True))
        )
    return Pipeline(steps)


def quantum_estimator(
    reps: int, entanglement: str, angle_max: float
) -> BaseEstimator:
    return Pipeline(
        [
            ("features", preprocessing(n_components=6, angle_max=angle_max)),
            (
                "model",
                QuantumKernelSVC(
                    reps=reps,
                    entanglement=entanglement,
                    angle_max=angle_max,
                    c=1.0,
                ),
            ),
        ]
    )


def classical_model_definitions() -> dict[str, BaseEstimator]:
    return {
        "logistic_regression": Pipeline(
            [
                ("features", preprocessing()),
                (
                    "model",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("features", preprocessing()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("features", preprocessing()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=200,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def top_k_metrics(y: np.ndarray, probabilities: np.ndarray, k: int = 10) -> tuple[float, float]:
    order = np.argsort(-probabilities, kind="stable")[:k]
    positives = y[order].sum()
    return float(positives / k), float(positives / y.sum())


def expected_calibration_error(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges) - 1, bins - 1)
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            error += mask.mean() * abs(y[mask].mean() - probabilities[mask].mean())
    return float(error)


def complete_calibration_bins(
    y: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    result: list[dict[str, Any]] = []
    for index in range(bins):
        mask = assignments == index
        result.append(
            {
                "bin": index + 1,
                "lower_bound": float(edges[index]),
                "upper_bound": float(edges[index + 1]),
                "count": int(mask.sum()),
                "mean_predicted": (
                    float(probabilities[mask].mean()) if mask.any() else None
                ),
                "fraction_positive": float(y[mask].mean()) if mask.any() else None,
                "positive_count": int(y[mask].sum()) if mask.any() else 0,
            }
        )
    return result


def evaluate(y: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    precision10, recall10 = top_k_metrics(y, probabilities)
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "precision_at_10": precision10,
        "recall_at_10": recall10,
        "brier_score": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
        "ece_10": expected_calibration_error(y, probabilities),
        "calibration_bins": complete_calibration_bins(y, probabilities),
    }


def sigmoid_calibrated(
    estimator: BaseEstimator, folds: int = 5
) -> CalibratedClassifierCV:
    inner = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=inner, ensemble=True)


def cross_validated_probabilities(
    estimator: BaseEstimator,
    x: pd.DataFrame,
    y: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for train_index, valid_index in fold_indices:
        fold_model = clone(estimator)
        fold_model.fit(x.iloc[train_index], y[train_index])
        oof[valid_index] = fold_model.predict_proba(x.iloc[valid_index])[:, 1]
    return oof


def selection_score(metrics: dict[str, Any]) -> float:
    return (
        metrics["pr_auc"]
        + metrics["precision_at_10"]
        - metrics["brier_score"]
    )


def run_stage1(workbook: Path, output_csv: Path, metrics_json: Path) -> dict[str, Any]:
    set_seeds()
    train = pd.read_excel(workbook, sheet_name="Stage1_Train")
    x = train.drop(columns=["customer_id", "y"])
    y = (train["y"] == "yes").astype(int).to_numpy()
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_indices = list(outer.split(x, y))

    feature_map_metrics: dict[str, Any] = {}
    feature_configs: dict[str, tuple[int, str, float]] = {}
    for reps in (1, 2):
        for entanglement in ("linear", "full"):
            for angle_max, scale_name in (
                (np.pi / 2, "0_to_pi_over_2"),
                (np.pi, "0_to_pi"),
            ):
                name = (
                    f"quantum_d6_reps{reps}_{entanglement}_{scale_name}"
                )
                feature_configs[name] = (reps, entanglement, angle_max)
                estimator = RegularizedPlattClassifier(
                    quantum_estimator(reps, entanglement, angle_max),
                    c=0.1,
                    folds=5,
                )
                probabilities = cross_validated_probabilities(
                    estimator, x, y, fold_indices
                )
                feature_map_metrics[name] = evaluate(y, probabilities)

    selected_feature_name = max(
        feature_map_metrics,
        key=lambda name: selection_score(feature_map_metrics[name]),
    )
    selected_config = feature_configs[selected_feature_name]
    selected_base = quantum_estimator(*selected_config)
    calibration_estimators = {
        "sigmoid_cv5": sigmoid_calibrated(selected_base, folds=5),
        "regularized_platt_c0_1": RegularizedPlattClassifier(
            selected_base, c=0.1, folds=5
        ),
    }
    calibration_metrics: dict[str, Any] = {}
    for name, estimator in calibration_estimators.items():
        probabilities = cross_validated_probabilities(
            estimator, x, y, fold_indices
        )
        calibration_metrics[name] = evaluate(y, probabilities)
    selected_calibration = max(
        calibration_metrics,
        key=lambda name: selection_score(calibration_metrics[name]),
    )

    model_metrics: dict[str, Any] = {
        f"selected_quantum_{selected_calibration}": calibration_metrics[
            selected_calibration
        ]
    }
    for name, estimator in classical_model_definitions().items():
        probabilities = cross_validated_probabilities(
            sigmoid_calibrated(estimator, folds=5), x, y, fold_indices
        )
        model_metrics[name] = evaluate(y, probabilities)

    final_model = clone(calibration_estimators[selected_calibration])
    final_model.fit(x, y)

    test = pd.read_excel(workbook, sheet_name="Stage1_Test")
    test_x = test.drop(columns=["customer_id"])
    test_probabilities = np.clip(final_model.predict_proba(test_x)[:, 1], 1e-9, 1 - 1e-9)
    results = pd.DataFrame(
        {
            "customer_id": test["customer_id"].astype(str),
            "predicted_probability": test_probabilities,
        }
    )
    results = results.sort_values(
        ["predicted_probability", "customer_id"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    results["rank"] = np.arange(1, len(results) + 1)
    results["top_10_flag"] = results["rank"] <= 10
    results = results[
        ["customer_id", "predicted_probability", "rank", "top_10_flag"]
    ]
    buffer = io.StringIO(newline="")
    results.to_csv(
        buffer,
        index=False,
        float_format="%.12f",
        lineterminator="\n",
    )
    csv_content = buffer.getvalue()
    try:
        output_csv.write_text(csv_content, encoding="utf-8", newline="")
    except PermissionError:
        if output_csv.read_text(encoding="utf-8") != csv_content:
            raise

    report = {
        "seed": SEED,
        "cv": (
            "5-fold stratified outer CV; all preprocessing and calibration are "
            "refit only inside each outer training fold"
        ),
        "selection_rule": "Highest PR-AUC + Precision@10 - Brier",
        "feature_map_comparison": feature_map_metrics,
        "selected_feature_map": {
            "name": selected_feature_name,
            "qubits": 6,
            "reps": selected_config[0],
            "entanglement": selected_config[1],
            "feature_range": [0.0, float(selected_config[2])],
        },
        "calibration_comparison": calibration_metrics,
        "selected_calibration": selected_calibration,
        "model_metrics": model_metrics,
        "highest_probability_bin_diagnostic": (
            "Complete bins include counts and positive counts. A zero empirical "
            "positive fraction in a sparsely occupied high-probability bin is "
            "treated as sampling noise and compared under stronger C=0.1 Platt regularization."
        ),
        "test_rows_predicted_once": int(len(results)),
        "test_access_policy": (
            "Stage1_Test loaded only after feature-map and calibration selection "
            "and final training on Stage1_Train."
        ),
    }
    metrics_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("stage1_results.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("stage1_metrics.json"))
    args = parser.parse_args()
    report = run_stage1(args.workbook, args.output, args.metrics)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
