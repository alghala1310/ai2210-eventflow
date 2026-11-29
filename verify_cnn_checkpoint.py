import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
from sklearn.metrics import log_loss
import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from eventflow_data import EventWindows, load_eventflow


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_from_notebook(notebook_path: Path, configuration: dict):
    notebook = json.loads(notebook_path.read_text())
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            parsed = ast.parse("".join(cell["source"]))
            definitions.extend(
                node for node in parsed.body
                if isinstance(node, ast.ClassDef) and node.name == "CausalCNN"
            )
    if len(definitions) != 1:
        raise ValueError("Expected exactly one CausalCNN definition in the notebook")
    namespace = {"torch": torch, "nn": nn, "F": functional, "CONFIG": configuration}
    definition = ast.Module(body=definitions, type_ignores=[])
    exec(compile(definition, str(notebook_path), "exec"), namespace)
    return namespace["CausalCNN"](configuration)


def parameter_fingerprint(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_checkpoint(
    data_dir: str = "data", record_path: str = "results/cnn_result.json",
    contract_path: str = "results/cnn_data_contract.json", notebook_path: str = "EventFlow_CNN.ipynb",
    output_path: str = "results/cnn_checkpoint_review.json", source_ref: str | None = None,
) -> dict:
    torch.set_num_threads(4)
    record = json.loads(Path(record_path).read_text())
    contract = json.loads(Path(contract_path).read_text())
    selection = record["selection"]
    experiment = record["experiments"][selection["experiment"]]
    checkpoint_info = selection["checkpoint"]
    checkpoint_path = Path(checkpoint_info["path"])
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != checkpoint_info["sha256"]:
        raise ValueError("Checkpoint hash differs from the selected CNN record")
    if torch.__version__.split("+")[0] != record["versions"]["torch"].split("+")[0]:
        raise ValueError("Installed PyTorch version differs from the recorded training version")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["configuration"] != selection["configuration"] or checkpoint["epoch"] != checkpoint_info["epoch"]:
        raise ValueError("Checkpoint configuration or epoch differs from the selection")
    if not math.isclose(checkpoint["validation_log_loss"], checkpoint_info["validation_log_loss"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Checkpoint score metadata differs from the recorded selection")

    baseline_path = Path(record["split_source"])
    baseline = json.loads(baseline_path.read_text())
    if contract["data_sha256"] != baseline["data_sha256"] or record["data_sha256"] != baseline["data_sha256"]:
        raise ValueError("CNN data fingerprints differ from the shared data")
    for split in ["training", "validation"]:
        digest = hashlib.sha256(json.dumps(
            sorted(baseline[f"{split}_sequence_ids"]), separators=(",", ":"),
        ).encode()).hexdigest()
        if digest != contract[f"{split}_sequence_ids_sha256"]:
            raise ValueError(f"CNN {split} histories differ from the saved shared split")
    prepared = load_eventflow(data_dir, baseline_path)
    class_names = list(prepared.class_names)
    if any(order != class_names for order in [checkpoint["class_names"], record["class_names"], contract["class_names"]]):
        raise ValueError("Checkpoint output class order differs from the shared vocabulary")
    windows = EventWindows(prepared.validation_histories, prepared.class_names, selection["configuration"]["context_length"])
    if len(windows) != baseline["validation_rows"] or len(windows) != experiment["validation_rows"]:
        raise ValueError("Validation example count differs from the recorded experiment")
    expected_targets = prepared.examples("validation")["target_id"].to_numpy()
    if not np.array_equal(windows.event_ids[windows.current_positions + 1] - 1, expected_targets):
        raise ValueError("CNN validation targets differ from the shared examples")
    model = model_from_notebook(Path(notebook_path), checkpoint["configuration"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    before = parameter_fingerprint(model)
    total_loss = 0.0
    sklearn_loss = 0.0
    example_count = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for tokens, targets, lengths in DataLoader(windows, batch_size=checkpoint["configuration"]["batch_size"], shuffle=False):
            logits = model(tokens, lengths).double()
            probabilities = logits.softmax(dim=1)
            if not torch.isfinite(logits).all() or not torch.isfinite(probabilities).all():
                raise ValueError("Model produced nonfinite logits or probabilities")
            if probabilities.shape != (len(targets), len(class_names)):
                raise ValueError("Model probability shape differs from the shared class order")
            torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(len(targets), dtype=torch.float64))
            total_loss += functional.cross_entropy(logits, targets, reduction="sum").item()
            sklearn_loss += log_loss(targets.numpy(), probabilities.numpy(), labels=np.arange(len(class_names)), normalize=False)
            example_count += len(targets)
            if example_count % 51200 == 0:
                print(f"Validated {example_count:,} of {len(windows):,} examples", flush=True)
    measured = total_loss / example_count
    independently_measured = sklearn_loss / example_count
    if example_count != len(windows) or not math.isclose(measured, independently_measured, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Validation coverage or independent Log Loss calculation failed")
    unchanged = parameter_fingerprint(model) == before and file_sha256(checkpoint_path) == checkpoint_hash
    if not unchanged:
        raise ValueError("Model parameters or checkpoint changed during evaluation")
    expected = checkpoint_info["validation_log_loss"]
    tolerance = 1e-5
    passed = math.isclose(measured, expected, rel_tol=0, abs_tol=tolerance)
    result = {
        "review": "selected_cnn_checkpoint_cpu_reproduction",
        "passed": passed,
        "source_ref": source_ref,
        "validation_examples": example_count,
        "expected_validation_log_loss": expected,
        "measured_validation_log_loss": measured,
        "sklearn_validation_log_loss": independently_measured,
        "absolute_difference": abs(measured - expected),
        "absolute_tolerance": tolerance,
        "tolerance_note": "Chosen before evaluation to allow small CPU-versus-MPS numerical differences.",
        "device": "cpu", "training_device_in_source_record": experiment["device"],
        "cpu_threads": torch.get_num_threads(), "evaluation_seconds": time.perf_counter() - started,
        "configuration": checkpoint["configuration"], "selected_epoch": checkpoint["epoch"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "class_order": class_names,
        "checkpoint_sha256": checkpoint_hash,
        "notebook_sha256": file_sha256(notebook_path),
        "record_sha256": file_sha256(record_path),
        "contract_sha256": file_sha256(contract_path),
        "uv_lock_sha256": file_sha256("uv.lock"),
        "pyproject_sha256": file_sha256("pyproject.toml"),
        "checks": {"data_and_split_contract": True, "shared_target_alignment": True,
                   "checkpoint_class_order": True, "probabilities_valid": True,
                   "complete_validation_coverage": True, "independent_log_loss_agreement": True,
                   "parameters_and_checkpoint_unchanged": unchanged},
        "environment": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "scikit_learn": importlib.metadata.version("scikit-learn"),
            "isolated_virtual_environment": sys.prefix != sys.base_prefix,
            "torch_loaded_from_virtual_environment": Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "platform": platform.platform(),
        },
        "training_performed": False, "test_labels_accessed": False,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Expected validation Log Loss {expected:.12f}")
    print(f"Measured validation Log Loss {measured:.12f}")
    print(f"Absolute difference {abs(measured - expected):.12g}, tolerance {tolerance}")
    print(f"Saved checkpoint review to {destination}")
    if not passed:
        raise RuntimeError("Saved CNN failed the predefined score-reproduction tolerance")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reload the selected CNN and reproduce its validation score on CPU")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--record", default="results/cnn_result.json")
    parser.add_argument("--contract", default="results/cnn_data_contract.json")
    parser.add_argument("--notebook", default="EventFlow_CNN.ipynb")
    parser.add_argument("--output", default="results/cnn_checkpoint_review.json")
    parser.add_argument("--source-ref")
    args = parser.parse_args()
    verify_checkpoint(args.data_dir, args.record, args.contract, args.notebook, args.output, args.source_ref)


if __name__ == "__main__":
    main()
