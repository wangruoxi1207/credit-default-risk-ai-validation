"""Credit default risk analysis.

This script reproduces the core workflow from the combined portfolio project:
borrower segmentation, logistic regression, and a Random Forest comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Default.csv"
OUTPUT_DIR = ROOT / "outputs"
PUBLIC_DATA_URLS = (
    "https://raw.githubusercontent.com/selva86/datasets/master/Default.csv",
    "https://raw.githubusercontent.com/JWarmenhoven/ISLR-python/master/Notebooks/Data/Default.csv",
)


def load_default_data() -> pd.DataFrame:
    """Load the ISLR Default dataset from local data or a public fallback."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        last_error: Exception | None = None
        for url in PUBLIC_DATA_URLS:
            try:
                df = pd.read_csv(url)
                break
            except Exception as exc:  # pragma: no cover - depends on network
                last_error = exc
        else:
            raise RuntimeError(
                "Could not load data. Add data/Default.csv and rerun the script."
            ) from last_error

    df.columns = [c.strip().lower() for c in df.columns]
    expected = {"default", "student", "balance", "income"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    return df[list(expected)].copy()


def encode_binary(series: pd.Series, positive: str = "Yes") -> pd.Series:
    return series.astype(str).str.strip().eq(positive).astype(int)


def segmentation_summary(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    scaled = StandardScaler().fit_transform(df[["balance", "income"]])
    model = KMeans(n_clusters=k, random_state=123, n_init=25)
    df = df.copy()
    df["cluster"] = model.fit_predict(scaled) + 1
    df["default_flag"] = encode_binary(df["default"])

    summary = (
        df.groupby("cluster", as_index=False)
        .agg(
            n=("default", "size"),
            mean_balance=("balance", "mean"),
            mean_income=("income", "mean"),
            default_rate=("default_flag", "mean"),
        )
        .sort_values("default_rate", ascending=False)
    )
    summary["default_rate"] = summary["default_rate"].round(4)
    return summary, df


def build_features(df: pd.DataFrame, include_cluster: bool) -> tuple[pd.DataFrame, pd.Series]:
    features = df[["balance", "income"]].copy()
    features["student_yes"] = encode_binary(df["student"])

    if include_cluster:
        cluster_dummies = pd.get_dummies(df["cluster"], prefix="cluster", drop_first=True)
        features = pd.concat([features, cluster_dummies], axis=1)

    target = encode_binary(df["default"])
    return features, target


def evaluate_classifier(name: str, y_true: Iterable[int], probabilities: Iterable[float]) -> dict:
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()

    return {
        "model": name,
        "auc": roc_auc_score(y_true, probabilities),
        "accuracy": accuracy_score(y_true, predictions),
        "sensitivity": recall_score(y_true, predictions, zero_division=0),
        "specificity": tn / (tn + fp),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
    }


def fit_logistic_model(
    df: pd.DataFrame, include_cluster: bool, train_index: pd.Index, test_index: pd.Index
) -> dict:
    x, y = build_features(df, include_cluster=include_cluster)
    model = LogisticRegression(max_iter=1000, class_weight=None)
    model.fit(x.loc[train_index], y.loc[train_index])
    probabilities = model.predict_proba(x.loc[test_index])[:, 1]
    name = "Logistic + clusters" if include_cluster else "Logistic baseline"
    return evaluate_classifier(name, y.loc[test_index], probabilities)


def fit_random_forest(df: pd.DataFrame, train_index: pd.Index, test_index: pd.Index) -> dict:
    x, y = build_features(df, include_cluster=False)
    model = RandomForestClassifier(
        n_estimators=500,
        random_state=123,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
    )
    model.fit(x.loc[train_index], y.loc[train_index])
    probabilities = model.predict_proba(x.loc[test_index])[:, 1]
    return evaluate_classifier("Random Forest", y.loc[test_index], probabilities)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_df = load_default_data()

    cluster_summary, modeled_df = segmentation_summary(raw_df, k=3)
    _, target = build_features(modeled_df, include_cluster=False)
    train_index, test_index = train_test_split(
        modeled_df.index,
        test_size=0.30,
        random_state=123,
        stratify=target,
    )

    results = [
        fit_logistic_model(modeled_df, False, train_index, test_index),
        fit_logistic_model(modeled_df, True, train_index, test_index),
        fit_random_forest(modeled_df, train_index, test_index),
    ]

    result_df = pd.DataFrame(results)
    cluster_summary.to_csv(OUTPUT_DIR / "cluster_summary.csv", index=False)
    result_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    print("\nCluster summary")
    print(cluster_summary.to_string(index=False))
    print("\nModel results")
    print(result_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
