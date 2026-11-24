import argparse
from dataclasses import dataclass
import hashlib
import json
import operator
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    train_histories: pd.DataFrame
    validation_histories: pd.DataFrame
    test_histories: pd.DataFrame
    class_names: tuple[str, ...]
    categorical_features: list[str]
    numeric_features: list[str]

    def examples(self, split: str) -> pd.DataFrame:
        histories = {
            "train": self.train_histories,
            "validation": self.validation_histories,
        }[split]
        examples = histories.copy()
        examples["target"] = examples.groupby("sequence_id", sort=False)["event_type"].shift(-1)
        examples = examples.dropna(subset=["target"]).reset_index(drop=True)
        class_to_id = {name: index for index, name in enumerate(self.class_names)}
        examples["target_id"] = examples["target"].map(class_to_id).astype("int64")
        return examples


def _ordered_histories(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    required = ["sequence_id", "event_index", "timestamp", "event_type"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns {sorted(missing)}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError(f"{name} has empty or incomplete event identifiers")
    positions = frame["event_index"]
    if not pd.api.types.is_numeric_dtype(positions) or not np.isfinite(positions).all():
        raise ValueError(f"{name} event_index must contain finite numbers")
    if (positions < 0).any() or (positions % 1 != 0).any():
        raise ValueError(f"{name} event_index must contain nonnegative integers")
    if frame.duplicated(["sequence_id", "event_index"]).any():
        raise ValueError(f"{name} contains duplicate sequence/event indices")
    ordered = frame.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    if not pd.api.types.is_numeric_dtype(ordered["timestamp"]) or not np.isfinite(ordered["timestamp"]).all():
        raise ValueError(f"{name} timestamps must contain finite numbers")
    if (ordered.groupby("sequence_id", sort=False)["timestamp"].diff() < 0).any():
        raise ValueError(f"{name} timestamps disagree with event_index ordering")
    return ordered


def load_eventflow(
    data_dir: str | Path = "data",
    split_path: str | Path = "results/baseline_result.json",
) -> PreparedData:
    record = json.loads(Path(split_path).read_text())
    frames = {}
    for filename in ["eventflow_train.csv", "eventflow_test.csv"]:
        path = Path(data_dir) / filename
        with path.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        if fingerprint != record["data_sha256"][filename]:
            raise ValueError(f"{filename} differs from the dataset used for the baseline")
        frames[filename] = _ordered_histories(pd.read_csv(path), filename)

    train_ids = record["training_sequence_ids"]
    validation_ids = record["validation_sequence_ids"]
    if len(set(train_ids)) != len(train_ids) or len(set(validation_ids)) != len(validation_ids):
        raise ValueError("Saved split contains duplicate sequence IDs")
    if not train_ids or not validation_ids or set(train_ids) & set(validation_ids):
        raise ValueError("Training and validation sequence IDs must be nonempty and disjoint")
    training = frames["eventflow_train.csv"]
    testing = frames["eventflow_test.csv"]
    if set(train_ids) | set(validation_ids) != set(training["sequence_id"]):
        raise ValueError("Saved split does not cover the training histories exactly")
    if set(training["sequence_id"]) & set(testing["sequence_id"]):
        raise ValueError("Training histories overlap the test histories")

    local_train = training[training["sequence_id"].isin(train_ids)].reset_index(drop=True)
    local_validation = training[training["sequence_id"].isin(validation_ids)].reset_index(drop=True)
    training_targets = local_train.groupby("sequence_id", sort=False)["event_type"].shift(-1).dropna()
    classes = tuple(sorted(training_targets.unique()))
    for name, frame in [("training", local_train), ("validation", local_validation), ("test", testing)]:
        unknown = set(frame["event_type"]) - set(classes)
        if unknown:
            raise ValueError(f"{name} contains events outside the training class vocabulary {unknown}")
        feature_cols = record["categorical_features"] + record["numeric_features"]
        if set(feature_cols) - set(frame.columns):
            raise ValueError(f"{name} is missing baseline features")

    prepared = PreparedData(
        local_train, local_validation, testing, classes,
        record["categorical_features"], record["numeric_features"],
    )
    for split, expected in [("train", "training_rows"), ("validation", "validation_rows")]:
        if len(prepared.examples(split)) != record[expected]:
            raise ValueError(f"{split} example count differs from the baseline")
    return prepared


class EventWindows:
    def __init__(self, histories: pd.DataFrame, class_names: tuple[str, ...], context_length: int = 32):
        self.context_length = operator.index(context_length)
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        if not class_names or len(set(class_names)) != len(class_names):
            raise ValueError("class_names must contain unique event names")
        ordered = _ordered_histories(histories, "window histories")
        class_to_id = {name: index for index, name in enumerate(class_names)}
        encoded = ordered["event_type"].map(class_to_id)
        if encoded.isna().any():
            raise ValueError("Window histories contain an unknown event type")
        self.event_ids = encoded.to_numpy(dtype=np.int64) + 1
        history_sizes = ordered.groupby("sequence_id", sort=False).size().to_numpy()
        starts = np.cumsum(history_sizes) - history_sizes
        self.history_starts = np.repeat(starts, np.maximum(history_sizes - 1, 0))
        self.current_positions = np.concatenate([
            np.arange(start, start + size - 1, dtype=np.int64)
            for start, size in zip(starts, history_sizes)
        ])

    def __len__(self) -> int:
        return len(self.current_positions)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, int]:
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        position = self.current_positions[index]
        start = max(self.history_starts[index], position - self.context_length + 1)
        observed = self.event_ids[start:position + 1]
        tokens = np.zeros(self.context_length, dtype=np.int64)
        tokens[:len(observed)] = observed
        target_id = int(self.event_ids[position + 1] - 1)
        return tokens, target_id, len(observed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the shared EventFlow dataset and saved split")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-path", default="results/baseline_result.json")
    args = parser.parse_args()
    prepared = load_eventflow(args.data_dir, args.split_path)
    report = {"class_names": prepared.class_names, "padding_token_id": 0}
    for split, histories in [("train", prepared.train_histories), ("validation", prepared.validation_histories)]:
        examples = prepared.examples(split)
        windows = EventWindows(histories, prepared.class_names)
        if len(windows) != len(examples):
            raise ValueError("Sequence windows and row examples disagree")
        if not np.array_equal(windows.event_ids[windows.current_positions + 1] - 1, examples["target_id"].to_numpy()):
            raise ValueError("Sequence targets differ from the baseline row targets")
        for index in sorted({0, len(windows) // 2, len(windows) - 1}):
            tokens, target_id, length = windows[index]
            if target_id != examples.iloc[index]["target_id"]:
                raise ValueError("Window target differs from the row target")
            if tokens[length - 1] != prepared.class_names.index(examples.iloc[index]["event_type"]) + 1:
                raise ValueError("Window does not end at the current observed event")
        report[split] = {"histories": int(histories["sequence_id"].nunique()), "examples": len(examples)}
    report["test_histories"] = int(prepared.test_histories["sequence_id"].nunique())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
