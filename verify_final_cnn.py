import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch

from run_final_cnn import freeze_selection, load_final_checkpoint, predict_final, save_json, sha256


def verify_final(data_dir="data", output_dir="results/final_cnn"):
    output = Path(output_dir)
    selection_path = Path("results/final_cnn_selection.json")
    plan = freeze_selection(selection_path)
    load_final_checkpoint(output, plan, selection_path)
    final = json.loads((output / "test_result.json").read_text())
    training = json.loads((output / "training_result.json").read_text())
    manifest = json.loads((output / "prediction_manifest.json").read_text())
    tolerance = 1e-5
    for key, filename in [("selection_sha256", selection_path), ("runner_sha256", "run_final_cnn.py"),
                          ("checkpoint_sha256", output / "model.pt"),
                          ("predictions_sha256", output / "test_probabilities.csv"),
                          ("test_labels_sha256", Path(data_dir) / "eventflow_test_labels.csv")]:
        if final[key] != sha256(filename):
            raise ValueError(f"Final result differs from {filename}")
    timestamps = [plan["frozen_at_utc"], training["completed_at_utc"], manifest["saved_at_utc"], final["labels_opened_at_utc"]]
    moments = [datetime.fromisoformat(value) for value in timestamps]
    if moments != sorted(moments) or moments[-2] >= moments[-1]:
        raise ValueError("Recorded freeze/train/predict/score chronology is invalid")
    if not training["training_from_scratch"] or training["test_labels_accessed"] or manifest["test_labels_accessed"]:
        raise ValueError("The final run did not follow the recorded label-use procedure")
    if training["training_histories"] != plan["training_histories"] or len(training["epochs"]) != plan["configuration"]["epochs"]:
        raise ValueError("Training coverage differs from the frozen plan")
    if any(epoch["training_examples"] != plan["training_examples"] for epoch in training["epochs"]):
        raise ValueError("An epoch omitted full-training examples")
    original_paths = [path for path in output.iterdir() if path.is_file() and path.name != "pipeline.lock"]
    before = {path: sha256(path) for path in original_paths}
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="eventflow-final-review-") as temporary:
        directory = Path(temporary)
        for filename in ["model.pt", "training_result.json"]:
            shutil.copyfile(output / filename, directory / filename)
        predict_final(plan, selection_path, directory, data_dir, torch.device("cpu"))
        replay = pd.read_csv(directory / "test_probabilities.csv", index_col="sequence_id")
    saved = pd.read_csv(output / "test_probabilities.csv", index_col="sequence_id")
    if not replay.index.equals(saved.index) or replay.columns.tolist() != plan["class_order"]:
        raise ValueError("CPU replay IDs or class order differ")
    if len(saved) != plan["test_histories"] or saved.columns.tolist() != plan["class_order"]:
        raise ValueError("Saved prediction shape differs from the frozen plan")
    difference = float(np.abs(saved.to_numpy() - replay.to_numpy()).max())
    labels = pd.read_csv(Path(data_dir) / "eventflow_test_labels.csv").set_index("sequence_id")["next_event"]
    if not labels.index.is_unique or set(labels.index) != set(saved.index):
        raise ValueError("Test answer IDs do not match the saved predictions")
    target_columns = pd.Index(plan["class_order"]).get_indexer(labels.loc[saved.index])
    if (target_columns < 0).any():
        raise ValueError("An answer is outside the frozen vocabulary")
    rows = np.arange(len(saved))
    manual_loss = float(-np.log(saved.to_numpy()[rows, target_columns]).mean())
    cpu_loss = float(-np.log(replay.to_numpy()[rows, target_columns]).mean())
    if abs(manual_loss - final["test_log_loss"]) > 1e-12:
        raise ValueError("Independent negative-log-probability calculation differs")
    if difference > tolerance or abs(cpu_loss - final["test_log_loss"]) > tolerance:
        raise ValueError("CPU inference does not reproduce the accepted result within tolerance")
    if any(sha256(path) != digest for path, digest in before.items()):
        raise ValueError("Verification changed accepted final artifacts")
    result = {
        "passed": True, "training_performed": False, "device": "cpu",
        "test_histories": len(saved), "absolute_tolerance": tolerance,
        "manual_test_log_loss": manual_loss, "cpu_replay_test_log_loss": cpu_loss,
        "maximum_probability_difference": difference,
        "absolute_log_loss_difference": abs(cpu_loss - final["test_log_loss"]),
        "recorded_chronology_verified": True, "full_training_coverage_verified": True,
        "accepted_artifacts_unchanged": True, "fresh_environment_claimed": False,
        "checkpoint_sha256": sha256(output / "model.pt"),
        "selection_sha256": sha256(selection_path), "verifier_sha256": sha256(__file__),
        "label_use": "Post-training verification of the fixed final evaluation only",
    }
    save_json(output / "reproduction_check.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify frozen final artifacts and replay all test predictions on CPU")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results/final_cnn")
    args = parser.parse_args()
    verify_final(args.data_dir, args.output_dir)
