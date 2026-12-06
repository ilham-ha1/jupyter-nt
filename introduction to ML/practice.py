"""Small utilities shared by the notebooks; model-building stays in the notebooks."""

from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def check_answer(label, actual, expected):
    """Leave unanswered exercises open, and fail clearly on an incorrect answer."""
    if actual is None:
        print(f"{label}: not answered yet")
        return
    if isinstance(expected, (float, np.floating)):
        correct = isinstance(actual, (int, float, np.number)) and math.isclose(
            float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-8
        )
    else:
        correct = actual == expected
    assert correct, f"{label}: check your calculation and the data split you used."
    print(f"{label}: correct")


def regression_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"mae": mean_absolute_error(actual, predicted), "mse": mse,
            "rmse": float(np.sqrt(mse)), "r2": r2_score(actual, predicted)}


def binary_metrics(actual, predicted, probability=None):
    result = {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
    }
    if probability is not None:
        result["roc_auc"] = roc_auc_score(actual, probability)
        result["average_precision"] = average_precision_score(actual, probability)
    return result


def cluster_metrics(features, labels):
    """Exclude noise from silhouette, but always report how much data was assigned."""
    labels = np.asarray(labels)
    assigned = labels != -1
    clusters = np.unique(labels[assigned])
    score = float("nan")
    if 1 < len(clusters) < int(assigned.sum()):
        score = silhouette_score(np.asarray(features)[assigned], labels[assigned])
    return {"clusters": len(clusters), "assigned_fraction": float(assigned.mean()),
            "silhouette_without_noise": score}


def load_weather():
    return pd.read_csv(DATA / "weather_practice.csv", parse_dates=["date"]).sort_values(
        ["date", "station"]
    ).reset_index(drop=True)


def split_weather(data):
    """Split on unique dates and leave one complete date unused at each boundary."""
    dates = np.sort(data["date"].unique())
    first = int(len(dates) * 0.6)
    second = int(len(dates) * 0.8)
    train = data.loc[data["date"] < dates[first - 1]].copy()
    validation = data.loc[
        (data["date"] >= dates[first]) & (data["date"] < dates[second - 1])
    ].copy()
    test = data.loc[data["date"] >= dates[second]].copy()
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    return train, validation, test


def weather_cv_splits(date_column, n_splits=3):
    """Return positional CV indices, keeping stations from the same date together."""
    dates = pd.Series(date_column).reset_index(drop=True)
    unique_dates = np.sort(dates.unique())
    result = []
    for train_days, validation_days in TimeSeriesSplit(n_splits=n_splits, gap=1).split(unique_dates):
        train = np.flatnonzero(dates.isin(unique_dates[train_days]).to_numpy())
        validation = np.flatnonzero(dates.isin(unique_dates[validation_days]).to_numpy())
        assert dates.iloc[train].max() < dates.iloc[validation].min()
        result.append((train, validation))
    return result


def artifact_dir(module):
    path = ARTIFACTS / module
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_environment(path):
    versions = {"python": sys.version.split()[0]}
    for package in ["numpy", "pandas", "scikit-learn", "matplotlib", "joblib", "xgboost", "umap-learn"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    Path(path).write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    return versions
