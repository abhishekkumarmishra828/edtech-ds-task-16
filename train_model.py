"""
Task 16: Model Deployment - Training Script

Creates a small loan approval model and saves it as a Pickle file.
The saved model is loaded by app.py for real-time prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATASET_PATH = BASE_DIR / "loan_approval_dataset.csv"
MODEL_PATH = MODEL_DIR / "loan_approval_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"


FEATURE_COLUMNS = [
    "age",
    "income",
    "credit_score",
    "loan_amount",
    "existing_debt",
    "years_employed",
    "missed_payments",
]


def create_dataset(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(220):
        age = int(rng.integers(21, 64))
        income = max(18000, int(rng.normal(65000, 23000)))
        credit_score = int(np.clip(rng.normal(680, 75), 430, 850))
        loan_amount = max(25000, int(rng.normal(180000, 72000)))
        existing_debt = max(0, int(rng.normal(30000, 24000)))
        years_employed = float(np.clip(rng.normal(6.5, 4.2), 0, 28))
        missed_payments = int(np.clip(rng.poisson(0.9), 0, 7))

        debt_to_income = existing_debt / income
        loan_to_income = loan_amount / income
        score = (
            0.015 * (credit_score - 650)
            + 0.30 * years_employed
            - 2.0 * debt_to_income
            - 0.35 * loan_to_income
            - 0.95 * missed_payments
            + rng.normal(0, 1.0)
        )
        approved = 1 if score > -1.9 else 0
        rows.append(
            {
                "age": age,
                "income": income,
                "credit_score": credit_score,
                "loan_amount": loan_amount,
                "existing_debt": existing_debt,
                "years_employed": round(years_employed, 2),
                "missed_payments": missed_payments,
                "approved": approved,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class LogisticModel:
    weights: list[float]
    bias: float
    mean: list[float]
    std: list[float]
    feature_columns: list[str]

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -40, 40)
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_scaled = (x - np.array(self.mean)) / np.array(self.std)
        return self._sigmoid(x_scaled @ np.array(self.weights) + self.bias)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(int)


def train_logistic_regression(x: np.ndarray, y: np.ndarray, epochs: int = 3000, lr: float = 0.08) -> tuple[np.ndarray, float]:
    weights = np.zeros(x.shape[1])
    bias = 0.0
    for _ in range(epochs):
        probabilities = 1 / (1 + np.exp(-(x @ weights + bias)))
        error = probabilities - y
        weights -= lr * (x.T @ error) / len(y)
        bias -= lr * error.mean()
    return weights, float(bias)


def train_test_split(x: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 7):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    test_count = int(len(y) * test_size)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = create_dataset()
    df.to_csv(DATASET_PATH, index=False)

    x = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["approved"].to_numpy(dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(x, y)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1
    x_train_scaled = (x_train - mean) / std
    x_test_scaled = (x_test - mean) / std

    weights, bias = train_logistic_regression(x_train_scaled, y_train)
    model = LogisticModel(
        weights=weights.round(6).tolist(),
        bias=round(bias, 6),
        mean=mean.round(6).tolist(),
        std=std.round(6).tolist(),
        feature_columns=FEATURE_COLUMNS,
    )

    y_pred = model.predict(x_test)
    metrics = calculate_metrics(y_test, y_pred)

    model_package = {
        "model_type": "Logistic Regression",
        "weights": model.weights,
        "bias": model.bias,
        "mean": model.mean,
        "std": model.std,
        "feature_columns": model.feature_columns,
    }

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model_package, file)

    METRICS_PATH.write_text(
        json.dumps(
            {
                "model": "Logistic Regression",
                "dataset_rows": len(df),
                "train_rows": len(x_train),
                "test_rows": len(x_test),
                "feature_columns": FEATURE_COLUMNS,
                "metrics": metrics,
                "pickle_file": str(MODEL_PATH.name),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved dataset: {DATASET_PATH}")
    print(f"Saved model pickle: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
