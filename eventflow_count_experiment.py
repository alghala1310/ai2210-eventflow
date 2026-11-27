import argparse
import hashlib
import json
import operator
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from eventflow_data import load_eventflow


def recent_event_counts(
    rows: pd.DataFrame, class_names: tuple[str, ...], window: int = 10,
) -> pd.DataFrame:
    window = operator.index(window)
    if window <= 0:
        raise ValueError("window must be positive")
    if not rows.index.is_unique:
        raise ValueError("Rows must have unique indices for feature alignment")
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must contain unique event names")
    if rows[["sequence_id", "event_index", "event_type"]].isna().any().any():
        raise ValueError("Event identifiers must be present")
    if rows.duplicated(["sequence_id", "event_index"]).any():
        raise ValueError("Duplicate sequence/event indices")
    if set(rows["event_type"]) - set(class_names):
        raise ValueError("Event outside the training class vocabulary")
    ordered = rows.sort_values(["sequence_id", "event_index"], kind="stable")
    indicators = pd.get_dummies(ordered["event_type"], dtype="float32")
    indicators = indicators.reindex(columns=class_names, fill_value=0)
    counts = (
        indicators.groupby(ordered["sequence_id"], sort=False)
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .reindex(rows.index)
        .astype("float32")
    )
    counts.columns = [f"recent_{window}_count_{name}" for name in class_names]
    return counts


def run_experiment(data_dir: str, split_path: str, output_dir: str) -> dict:
    baseline_record = json.loads(Path(split_path).read_text())
    prepared = load_eventflow(data_dir, split_path)
    train_rows = prepared.examples("train")
    validation_rows = prepared.examples("validation")
    class_names = prepared.class_names
    categorical_cols = prepared.categorical_features
    base_numeric_cols = prepared.numeric_features
    del prepared

    count_started = time.perf_counter()
    train_counts = recent_event_counts(train_rows, class_names)
    validation_counts = recent_event_counts(validation_rows, class_names)
    count_seconds = time.perf_counter() - count_started
    expected_train_counts = train_rows.groupby("sequence_id", sort=False).cumcount().add(1).clip(upper=10)
    expected_validation_counts = validation_rows.groupby("sequence_id", sort=False).cumcount().add(1).clip(upper=10)
    if not np.array_equal(train_counts.sum(axis=1), expected_train_counts):
        raise ValueError("Training event counts disagree with observed history lengths")
    if not np.array_equal(validation_counts.sum(axis=1), expected_validation_counts):
        raise ValueError("Validation event counts disagree with observed history lengths")
    count_cols = train_counts.columns.tolist()
    train_rows = pd.concat([train_rows, train_counts], axis=1)
    validation_rows = pd.concat([validation_rows, validation_counts], axis=1)
    del train_counts, validation_counts

    runs = []
    for name, extra_cols in [("current_row", []), ("current_row_plus_recent_10_counts", count_cols)]:
        numeric_cols = base_numeric_cols + extra_cols
        feature_cols = categorical_cols + numeric_cols
        preprocessor = ColumnTransformer([
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical_cols),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_cols),
        ])
        model = Pipeline([
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=400)),
        ])
        print(f"Fitting {name}", flush=True)
        started = time.perf_counter()
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_rows[feature_cols], train_rows["target"])
        fit_seconds = time.perf_counter() - started
        if tuple(model.named_steps["model"].classes_) != class_names:
            raise ValueError("Model probability columns disagree with shared class order")
        with threadpool_limits(limits=1):
            probabilities = model.predict_proba(validation_rows[feature_cols])
        if not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Invalid class probabilities")
        if not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError("Probability rows must sum to one")
        score = float(log_loss(validation_rows["target"], probabilities, labels=class_names))
        convergence_messages = [
            str(message.message) for message in fit_warnings
            if issubclass(message.category, ConvergenceWarning)
        ]
        for message in fit_warnings:
            print(f"{message.category.__name__} {message.message}", flush=True)
        run = {
            "model": name,
            "validation_log_loss": score,
            "fit_seconds": fit_seconds,
            "iterations": model.named_steps["model"].n_iter_.tolist(),
            "converged": not convergence_messages,
            "convergence_warnings": convergence_messages,
            "categorical_features": categorical_cols,
            "numeric_features": numeric_cols,
        }
        runs.append(run)
        print(f"{name} validation log loss {score:.10f}, fit time {fit_seconds:.1f}s", flush=True)

    baseline_difference = runs[0]["validation_log_loss"] - baseline_record["validation_log_loss"]
    if not np.isclose(baseline_difference, 0, rtol=0, atol=1e-7):
        raise ValueError(f"Recomputed baseline differs from saved baseline by {baseline_difference}")
    delta = runs[1]["validation_log_loss"] - runs[0]["validation_log_loss"]
    result = {
        "experiment": "add_recent_10_event_counts",
        "window_length": 10,
        "includes_current_event": True,
        "early_history_rule": "Use all observed events when fewer than ten are available",
        "training_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "training_histories": int(train_rows["sequence_id"].nunique()),
        "validation_histories": int(validation_rows["sequence_id"].nunique()),
        "validation_unit": "all labeled rows of the same held-out histories as the baseline",
        "class_names": class_names,
        "logistic_regression": {"max_iter": 400, "C": 1.0, "solver": "lbfgs"},
        "preprocessing": {
            "categorical": "most-frequent imputation then one-hot encoding with unknown categories ignored",
            "numeric": "median imputation then standardization, including new count features",
            "fit_partition": "training histories only",
        },
        "split_record": str(split_path),
        "split_record_sha256": hashlib.sha256(Path(split_path).read_bytes()).hexdigest(),
        "data_sha256": baseline_record["data_sha256"],
        "count_feature_seconds": count_seconds,
        "runs": runs,
        "baseline_reproduction_difference": baseline_difference,
        "log_loss_change_with_counts": delta,
        "relative_log_loss_reduction_percent": -100 * delta / runs[0]["validation_log_loss"],
        "improved_on_this_validation_split": delta < 0,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "recent_10_counts_result.json"
    temporary_path = result_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(result, indent=2) + "\n")
    temporary_path.replace(result_path)
    table = pd.DataFrame([
        {key: run[key] for key in ["model", "validation_log_loss", "fit_seconds", "converged"]}
        for run in runs
    ])
    table.to_csv(output / "recent_10_counts_comparison.csv", index=False)
    print(f"Log-loss change with counts {delta:+.10f}", flush=True)
    print(f"Saved measured results to {result_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the supplied logistic baseline with recent event counts")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-path", default="results/baseline_result.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.split_path, args.output_dir)


if __name__ == "__main__":
    main()
