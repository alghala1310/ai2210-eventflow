import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from eventflow_data import EventWindows, load_eventflow
from verify_cnn_checkpoint import model_from_notebook, parameter_fingerprint


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def freeze_selection(path):
    cnn = json.loads(Path("results/cnn_result.json").read_text())
    review = json.loads(Path("results/cnn_checkpoint_review.json").read_text())
    baseline = json.loads(Path("results/baseline_result.json").read_text())
    counts = json.loads(Path("results/recent_10_counts_result.json").read_text())
    gru = json.loads(Path("results/gru_result.json").read_text())
    ranking = {
        "baseline": baseline["validation_log_loss"],
        "baseline_with_counts": counts["runs"][1]["validation_log_loss"],
        "gru": gru["selected_gru"]["validation_log_loss"],
        "cnn": cnn["selection"]["checkpoint"]["validation_log_loss"],
    }
    if min(ranking, key=ranking.get) != "cnn" or not review["passed"]:
        raise ValueError("The recorded validation decision or independent CNN review requires attention")
    if review["checkpoint_sha256"] != cnn["selection"]["checkpoint"]["sha256"]:
        raise ValueError("The independent review belongs to a different selected checkpoint")
    configuration = cnn["selection"]["configuration"]
    if torch.__version__.split("+")[0] != cnn["versions"]["torch"].split("+")[0]:
        raise ValueError("PyTorch version differs from the frozen model-development environment")
    expected = {
        "model": "causal_temporal_cnn", "configuration": configuration,
        "class_order": cnn["class_names"], "data_sha256": baseline["data_sha256"],
        "training_histories": 6500, "training_examples": 1197463, "test_histories": 900,
        "selection_basis": "Lowest recorded validation Log Loss, followed by the independently verified checkpoint",
        "validation_scores_for_selection": ranking,
        "training_rule": "Fresh random initialization, all training histories, exactly six epochs, final-epoch weights",
        "early_stopping": False, "test_driven_tuning": False,
        "execution_policy": "Use Apple MPS when available, otherwise CPU. CPU threads fixed at four. Record actual device.",
        "cnn_notebook_sha256": sha256("EventFlow_CNN.ipynb"),
        "cnn_record_sha256": sha256("results/cnn_result.json"),
        "independent_review_sha256": sha256("results/cnn_checkpoint_review.json"),
        "uv_lock_sha256": sha256("uv.lock"),
    }
    if configuration["epochs"] != 6 or configuration["seed"] != 2210:
        raise ValueError("The agreed six-epoch, seed-2210 procedure changed")
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(key) != value for key, value in expected.items()):
            raise ValueError("The frozen decision differs from current sources. Review it before starting another experiment.")
        return existing
    expected["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(path, expected)
    print(f"Frozen final model settings in {path}", flush=True)
    return expected


def device_for_run(requested):
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable in this execution environment")
    name = "mps" if requested == "auto" and torch.backends.mps.is_available() else requested
    return torch.device("cpu" if name == "auto" else name)


def load_final_checkpoint(output, plan, plan_path):
    checkpoint_path = output / "model.pt"
    training = json.loads((output / "training_result.json").read_text())
    if training["selection_sha256"] != sha256(plan_path) or training["checkpoint_sha256"] != sha256(checkpoint_path):
        raise ValueError("Saved final model differs from its training record or frozen decision")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["configuration"] != plan["configuration"] or checkpoint["class_names"] != plan["class_order"]:
        raise ValueError("Final checkpoint has different settings or class order")
    if checkpoint["selection_sha256"] != sha256(plan_path) or checkpoint["epoch"] != plan["configuration"]["epochs"]:
        raise ValueError("Final checkpoint differs from the fixed training procedure")
    return checkpoint


def train_final(plan, plan_path, output, data_dir, device):
    if (output / "model.pt").exists() or (output / "training_result.json").exists():
        load_final_checkpoint(output, plan, plan_path)
        print("Reusing verified final checkpoint. Use a separate output directory to reproduce training.", flush=True)
        return
    prepared = load_eventflow(data_dir)
    histories = pd.concat([prepared.train_histories, prepared.validation_histories], ignore_index=True)
    windows = EventWindows(histories, tuple(plan["class_order"]), plan["configuration"]["context_length"])
    if histories["sequence_id"].nunique() != plan["training_histories"] or len(windows) != plan["training_examples"]:
        raise ValueError("Full-training histories or examples differ from the frozen plan")
    del histories, prepared
    config = plan["configuration"]
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "mps":
        torch.mps.manual_seed(config["seed"])
    loader = DataLoader(windows, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]), num_workers=0)
    model = model_from_notebook(Path("EventFlow_CNN.ipynb"), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    initial_fingerprint = parameter_fingerprint(model)
    epochs = []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss, count = 0.0, 0
        for tokens, targets, lengths in loader:
            tokens, targets, lengths = tokens.to(device), targets.to(device), lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = functional.cross_entropy(model(tokens, lengths), targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss during the fixed final training run")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)
            count += len(targets)
        if count != plan["training_examples"]:
            raise ValueError("An epoch did not cover every supervised training example")
        measurement = {"epoch": epoch, "training_log_loss": total_loss / count,
                       "training_examples": count, "seconds": time.perf_counter() - epoch_started}
        epochs.append(measurement)
        print(json.dumps(measurement), flush=True)
    final_fingerprint = parameter_fingerprint(model)
    if final_fingerprint == initial_fingerprint:
        raise RuntimeError("Final training left all weights unchanged")
    checkpoint = {
        "state_dict": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
        "configuration": config, "class_names": plan["class_order"], "epoch": config["epochs"],
        "selection_sha256": sha256(plan_path), "training_examples": len(windows),
    }
    temporary = output / "model.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output / "model.pt")
    record = {
        "training_from_scratch": True, "selection_sha256": sha256(plan_path),
        "configuration": config, "training_histories": plan["training_histories"],
        "training_examples": len(windows), "epochs": epochs, "training_seconds": time.perf_counter() - started,
        "device": str(device), "cpu_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
        "checkpoint_sha256": sha256(output / "model.pt"),
        "initial_parameter_sha256": initial_fingerprint, "final_parameter_sha256": final_fingerprint,
        "test_labels_accessed": False, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(output / "training_result.json", record)


def predict_final(plan, plan_path, output, data_dir, device):
    checkpoint = load_final_checkpoint(output, plan, plan_path)
    path = output / "test_probabilities.csv"
    manifest_path = output / "prediction_manifest.json"
    if path.exists() and manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["selection_sha256"] != sha256(plan_path) or existing["checkpoint_sha256"] != sha256(output / "model.pt") or existing["predictions_sha256"] != sha256(path):
            raise ValueError("Existing predictions differ from the frozen model or saved manifest")
        print("Reusing verified saved predictions.", flush=True)
        return
    model = model_from_notebook(Path("EventFlow_CNN.ipynb"), plan["configuration"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    prepared = load_eventflow(data_dir)
    notebook = json.loads(Path("EventFlow_CNN.ipynb").read_text())
    names = {"history_prediction_inputs", "predict_history_probabilities"}
    definitions = [node for cell in notebook["cells"] if cell["cell_type"] == "code"
                   for node in ast.parse("".join(cell["source"])).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in definitions} != names or len(definitions) != 2:
        raise ValueError("Expected Member 3's two prediction helper definitions")
    namespace = {"torch": torch, "np": np, "pd": pd}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "EventFlow_CNN.ipynb", "exec"), namespace)
    before = parameter_fingerprint(model)
    probabilities = namespace["predict_history_probabilities"](
        prepared.test_histories, model, plan["class_order"],
        context_length=plan["configuration"]["context_length"], batch_size=plan["configuration"]["batch_size"],
    )
    if len(probabilities) != plan["test_histories"] or not probabilities.index.is_unique:
        raise ValueError("Expected exactly one probability vector per test history")
    if set(probabilities.index) != set(prepared.test_histories["sequence_id"]):
        raise ValueError("Predictions do not cover the observed test histories exactly")
    if parameter_fingerprint(model) != before:
        raise RuntimeError("Prediction changed the trained weights")
    temporary = path.with_suffix(".csv.tmp")
    probabilities.to_csv(temporary, float_format="%.17g")
    temporary.replace(path)
    save_json(manifest_path, {
        "selection_sha256": sha256(plan_path), "checkpoint_sha256": sha256(output / "model.pt"),
        "predictions_sha256": sha256(path), "test_histories": len(probabilities),
        "class_order": plan["class_order"], "device": str(device),
        "test_labels_accessed": False, "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"Saved probability vectors for {len(probabilities)} test histories before opening labels", flush=True)


def score_final(plan, plan_path, output, data_dir):
    load_final_checkpoint(output, plan, plan_path)
    manifest = json.loads((output / "prediction_manifest.json").read_text())
    prediction_path = output / "test_probabilities.csv"
    if manifest["selection_sha256"] != sha256(plan_path) or manifest["checkpoint_sha256"] != sha256(output / "model.pt"):
        raise ValueError("Prediction manifest differs from the frozen model")
    if manifest["predictions_sha256"] != sha256(prediction_path):
        raise ValueError("Saved predictions changed before final scoring")
    probabilities = pd.read_csv(prediction_path, index_col="sequence_id")
    if probabilities.columns.tolist() != plan["class_order"] or len(probabilities) != plan["test_histories"]:
        raise ValueError("Prediction shape or class order differs from the frozen decision")
    values = probabilities.to_numpy()
    if not probabilities.index.is_unique or not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Saved test probabilities are invalid")
    label_path = Path(data_dir) / "eventflow_test_labels.csv"
    labels_opened_at = datetime.now(timezone.utc).isoformat()
    labels = pd.read_csv(label_path)
    if labels[["sequence_id", "next_event"]].isna().any().any() or not labels["sequence_id"].is_unique:
        raise ValueError("Test labels contain incomplete or duplicate answers")
    if set(labels["sequence_id"]) != set(probabilities.index) or set(labels["next_event"]) - set(plan["class_order"]):
        raise ValueError("Test labels do not match the prediction IDs and class vocabulary")
    aligned = labels.set_index("sequence_id").loc[probabilities.index, "next_event"]
    score = float(log_loss(aligned, values, labels=plan["class_order"]))
    if not math.isfinite(score):
        raise ValueError("Final Log Loss must be finite")
    result_path = output / "test_result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing["selection_sha256"] != sha256(plan_path) or existing["checkpoint_sha256"] != sha256(output / "model.pt") or existing["predictions_sha256"] != sha256(prediction_path) or existing["test_labels_sha256"] != sha256(label_path):
            raise ValueError("Existing final result has different frozen inputs")
        if not math.isclose(existing["test_log_loss"], score, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Recomputed final score differs from the accepted result")
        print(f"Reproduced saved final test Log Loss {score:.10f}", flush=True)
        return existing
    result = {
        "status": "complete", "model": plan["model"], "test_log_loss": score,
        "test_histories": len(labels), "metric": "multiclass Log Loss using natural logarithms",
        "selection_sha256": sha256(plan_path), "checkpoint_sha256": sha256(output / "model.pt"),
        "predictions_sha256": sha256(prediction_path), "test_labels_sha256": sha256(label_path),
        "configuration": plan["configuration"], "class_order": plan["class_order"],
        "selection_frozen_at_utc": plan["frozen_at_utc"],
        "predictions_saved_at_utc": manifest["saved_at_utc"], "labels_opened_at_utc": labels_opened_at,
        "labels_usage": "Final scoring only, after model selection, training, and saved predictions",
        "cnn_validation_log_loss_for_selection": plan["validation_scores_for_selection"]["cnn"],
        "validation_and_test_note": "Validation averages held-out labeled event rows. Test averages one next-event prediction per held-out history.",
        "torch_version": str(torch.__version__), "runner_sha256": sha256(__file__),
    }
    save_json(result_path, result)
    print(f"Final test Log Loss {score:.10f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run the frozen final CNN training, prediction, and final scoring pipeline")
    parser.add_argument("--stage", choices=["freeze", "train", "predict", "score", "all"], default="all")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--selection", default="results/final_cnn_selection.json")
    parser.add_argument("--output-dir", default="results/final_cnn")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "pipeline.lock"), timeout=0):
        plan = freeze_selection(args.selection)
        if args.stage == "freeze":
            return
        device = device_for_run(args.device)
        print(f"Execution device {device}", flush=True)
        if args.stage in ["train", "all"]:
            train_final(plan, args.selection, output, args.data_dir, device)
        if args.stage in ["predict", "all"]:
            predict_final(plan, args.selection, output, args.data_dir, device)
        if args.stage in ["score", "all"]:
            score_final(plan, args.selection, output, args.data_dir)


if __name__ == "__main__":
    main()
