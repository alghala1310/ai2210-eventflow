import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def summarize_models(results_dir: str | Path = "results", output_dir: str | Path = "results") -> dict:
    results_dir = Path(results_dir)
    filenames = [
        "baseline_result.json", "recent_10_counts_result.json", "gru_result.json",
        "cnn_result.json", "cnn_data_contract.json", "shared_data_check.json",
        "cnn_checkpoint_review.json",
    ]
    records = {}
    provenance = {}
    for filename in filenames:
        path = results_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. The CNN files are supplied by PR #6.")
        content = path.read_bytes()
        records[filename] = json.loads(content)
        provenance[filename] = hashlib.sha256(content).hexdigest()
    baseline = records["baseline_result.json"]
    counts = records["recent_10_counts_result.json"]
    gru = records["gru_result.json"]
    cnn = records["cnn_result.json"]
    contract = records["cnn_data_contract.json"]
    shared = records["shared_data_check.json"]
    review = records["cnn_checkpoint_review.json"]
    for record in [counts, cnn, contract]:
        if record["data_sha256"] != baseline["data_sha256"]:
            raise ValueError("Model records reference different course data")
    for record in [counts, contract]:
        for key in ["training_rows", "validation_rows"]:
            if record[key] != baseline[key]:
                raise ValueError(f"Model records disagree on {key}")
    for partition in ["training", "validation"]:
        digest = hashlib.sha256(json.dumps(
            sorted(baseline[f"{partition}_sequence_ids"]), separators=(",", ":"),
        ).encode()).hexdigest()
        if digest != contract[f"{partition}_sequence_ids_sha256"]:
            raise ValueError(f"CNN {partition} histories differ from the shared split")
    class_names = shared["class_names"]
    if any(order != class_names for order in [gru["class_order"], cnn["class_names"], contract["class_names"], counts["class_names"]]):
        raise ValueError("Model class orders differ")
    if any(run["validation_examples"] != baseline["validation_rows"] for run in gru["runs"]):
        raise ValueError("GRU validation example count differs from the baseline")
    selected_gru = gru["selected_gru"]
    if selected_gru not in gru["runs"]:
        raise ValueError("Selected GRU is absent from its recorded experiment runs")
    selection = cnn["selection"]
    selected_cnn = cnn["experiments"][selection["experiment"]]
    if selected_cnn["configuration"] != selection["configuration"] or selected_cnn["selected_checkpoint"] != selection["checkpoint"]:
        raise ValueError("CNN selection disagrees with its experiment/checkpoint record")
    if selected_cnn["class_names"] != class_names:
        raise ValueError("Selected CNN class order differs from the shared vocabulary")
    if not math.isclose(selected_cnn["validation_log_loss"], selection["checkpoint"]["validation_log_loss"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Selected CNN score disagrees with its checkpoint metadata")
    if not math.isclose(selected_cnn["validation_log_loss"], selection["checkpoint"]["verified_validation_log_loss"], rel_tol=0, abs_tol=1e-5):
        raise ValueError("CNN author's checkpoint verification disagrees with its selected score")
    if review["passed"] is not True or not all(review["checks"].values()):
        raise ValueError("Independent CNN checkpoint review has not passed")
    if review["checkpoint_sha256"] != selection["checkpoint"]["sha256"]:
        raise ValueError("Independent review evaluated a different CNN checkpoint")
    if review["record_sha256"] != provenance["cnn_result.json"] or review["contract_sha256"] != provenance["cnn_data_contract.json"]:
        raise ValueError("CNN metadata changed since the independent checkpoint review")
    if review["class_order"] != class_names or review["configuration"] != selected_cnn["configuration"]:
        raise ValueError("Independent review has a different class order or CNN configuration")
    if review["validation_examples"] != baseline["validation_rows"]:
        raise ValueError("Independent review evaluated different validation examples")
    if review["training_performed"] or review["test_labels_accessed"]:
        raise ValueError("Expected a validation-only checkpoint review")
    if not review["environment"]["isolated_virtual_environment"] or not review["environment"]["torch_loaded_from_virtual_environment"]:
        raise ValueError("Independent review did not use the documented isolated environment")
    reviewed_loss = review["measured_validation_log_loss"]
    if not math.isfinite(reviewed_loss) or not math.isclose(reviewed_loss, selected_cnn["validation_log_loss"], rel_tol=0, abs_tol=1e-5):
        raise ValueError("Independent CNN score does not reproduce the selected loss")
    for key in ["training_rows", "validation_rows"]:
        if selected_cnn[key] != baseline[key]:
            raise ValueError(f"Selected CNN differs on {key}")
    count_runs = {run["model"]: run for run in counts["runs"]}
    if not math.isclose(count_runs["current_row"]["validation_log_loss"], baseline["validation_log_loss"], rel_tol=0, abs_tol=1e-7):
        raise ValueError("Count experiment did not reproduce the original baseline")
    improved = count_runs["current_row_plus_recent_10_counts"]
    rows = [
        dict(model="Original logistic regression", approach="logistic regression",
             validation_log_loss=baseline["validation_log_loss"],
             inputs="Current event, categorical context, and sensor readings", context_events=1,
             training_budget=f"lbfgs, max_iter={baseline['logistic_regression']['max_iter']}",
             recorded_seconds=baseline["fit_seconds"], timing_scope="Preprocessing and model fit",
             device="CPU", configuration=baseline["logistic_regression"],
             source_file="baseline_result.json", selection_rule="Supplied fixed baseline"),
        dict(model="Logistic regression with recent counts", approach="logistic regression",
             validation_log_loss=improved["validation_log_loss"],
             inputs="Original inputs plus 14 latest-10 event counts", context_events=10,
             training_budget=f"lbfgs, max_iter={counts['logistic_regression']['max_iter']}",
             recorded_seconds=improved["fit_seconds"], timing_scope="Preprocessing and model fit, excluding count construction",
             device="CPU", configuration=counts["logistic_regression"],
             source_file="recent_10_counts_result.json", selection_rule="One fixed count window, compared against baseline"),
        dict(model="GRU", approach="GRU", validation_log_loss=selected_gru["validation_log_loss"],
             inputs="Event identities only", context_events=selected_gru["context"],
             training_budget=f"{gru['training']['epochs']} epochs",
             recorded_seconds=None, timing_scope="Runtime absent from saved GRU record",
             device=gru["training"]["device"],
             configuration={**gru["training"], **selected_gru},
             source_file="gru_result.json", selection_rule="Best of two hidden sizes after two epochs"),
        dict(model="Causal temporal CNN", approach="causal temporal CNN",
             validation_log_loss=selected_cnn["validation_log_loss"],
             inputs="Event identities only", context_events=selected_cnn["configuration"]["context_length"],
             training_budget=f"{selected_cnn['configuration']['epochs']} epochs",
             recorded_seconds=selected_cnn["training_seconds"], timing_scope="Training epochs only, excluding validation and checkpoint checks",
             device=selected_cnn["device"], configuration=selected_cnn["configuration"],
             source_file="cnn_result.json", selection_rule=selection["criterion"]),
    ]
    for row in rows:
        score = row["validation_log_loss"]
        if not math.isfinite(score) or score < 0:
            raise ValueError("Validation scores must be finite and nonnegative")
        seconds = row["recorded_seconds"]
        if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
            raise ValueError("Recorded runtimes must be finite and nonnegative")
    winner = min(rows, key=lambda row: row["validation_log_loss"])
    gru_loss = selected_gru["validation_log_loss"]
    cnn_loss = selected_cnn["validation_log_loss"]
    result = {
        "status": "draft_pending_cnn_merge_and_team_decision",
        "metric": "multiclass validation log loss, lower is better",
        "validation_rows": baseline["validation_rows"],
        "training_histories": len(baseline["training_sequence_ids"]),
        "validation_histories": len(baseline["validation_sequence_ids"]),
        "class_order": class_names,
        "source_sha256": provenance,
        "models": rows,
        "lowest_recorded_validation_model": winner["model"],
        "provisional_recommendation": winner["model"],
        "cnn_log_loss_reduction_vs_gru": gru_loss - cnn_loss,
        "cnn_relative_log_loss_reduction_vs_gru_percent": 100 * (gru_loss - cnn_loss) / gru_loss,
        "cnn_selected_epoch": selection["checkpoint"]["epoch"],
        "cnn_author_checkpoint_verification_loss": selection["checkpoint"]["verified_validation_log_loss"],
        "cnn_independent_checkpoint_review": {
            "passed": True, "source_file": "cnn_checkpoint_review.json",
            "measured_validation_log_loss": reviewed_loss,
            "absolute_difference": abs(reviewed_loss - selected_cnn["validation_log_loss"]),
            "validation_examples": review["validation_examples"],
            "device": review["device"], "fresh_environment_verified": True,
        },
        "cnn_selected_experiment_seconds": selected_cnn["experiment_seconds"],
        "checks": {
            "data_fingerprints_match_where_recorded": True,
            "cnn_sequence_membership_matches_baseline_contract": True,
            "class_orders_match": True,
            "validation_example_counts_match": True,
            "gru_split_membership_evidence": "Reviewed notebook uses shared load_eventflow/EventWindows. Exact history IDs are absent from the GRU result JSON.",
        },
        "caveats": [
            "Four table rows represent three model families. Two rows are versions of logistic regression.",
            f"CNN has {selected_cnn['configuration']['epochs']} training epochs, while GRU has {gru['training']['epochs']}. Their checkpoint-selection procedures also differ.",
            f"CNN device is {selected_cnn['device']}, while GRU device is {gru['training']['device']}. Timing comparisons depend on the recorded hardware and measurement scopes.",
            "GRU runtime is not recorded. The table cannot establish which deep model is faster.",
            "Logistic models include sensor/context fields, while the temporal models use event identities only.",
            "The CNN-GRU score gap comes from one validation split and seed, with unequal tuning budgets. No significance or architecture-only superiority claim is made.",
            "The independent fresh-environment CPU checkpoint review passed. Team agreement and final-training decisions remain pending.",
        ],
        "before_final_selection": [
            "Review and merge Member 3's PR #6. The shared PyTorch setup and independent verification are already supplied by merged PR #8.",
            "Refresh this comparison if recorded model results change.",
            "Obtain team agreement and record the frozen model configuration and final-training procedure.",
            "Evaluate the agreed final model on the test set after freezing choices.",
        ],
        "test_evaluation_performed_by_comparison": False,
    }
    result = include_final_run(result, results_dir, selected_cnn, class_names)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    columns = ["model", "validation_log_loss", "inputs", "context_events", "training_budget", "recorded_seconds", "timing_scope", "device"]
    with (output / "model_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "model_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(f"{row['model']} | validation log loss {row['validation_log_loss']:.6f}")
    print(f"Validation recommendation {winner['model']}")
    if "final_test_evaluation" in result:
        print(f"Separate final test log loss {result['final_test_evaluation']['test_log_loss']:.10f}")
    print(f"Saved comparison in {output}")
    return result


def include_final_run(result: dict, results_dir: Path, selected_cnn: dict, class_names: list[str]) -> dict:
    selection_path = results_dir / "final_cnn_selection.json"
    if not selection_path.exists():
        return result
    plan = json.loads(selection_path.read_text())
    selection_hash = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    if plan["configuration"] != selected_cnn["configuration"] or plan["class_order"] != class_names:
        raise ValueError("Frozen final model differs from the validation-selected CNN")
    if plan["cnn_record_sha256"] != result["source_sha256"]["cnn_result.json"]:
        raise ValueError("CNN development record changed after final selection")
    result["validation_recommendation"] = result.pop("provisional_recommendation")
    result["frozen_final_model"] = plan["model"]
    result["caveats"][-1] = "The independent fresh-environment CPU checkpoint review passed. Final settings were frozen before test evaluation."
    result["source_sha256"]["final_cnn_selection.json"] = selection_hash
    result["status"] = "selection_frozen_final_run_pending"
    final_path = results_dir / "final_cnn" / "test_result.json"
    if not final_path.exists():
        return result
    final = json.loads(final_path.read_text())
    training_path = results_dir / "final_cnn" / "training_result.json"
    training = json.loads(training_path.read_text())
    if final["selection_sha256"] != selection_hash or training["selection_sha256"] != selection_hash:
        raise ValueError("Final results refer to a different frozen decision")
    if final["configuration"] != plan["configuration"] or final["class_order"] != class_names:
        raise ValueError("Final test result has different model settings")
    for filename, key in [("model.pt", "checkpoint_sha256"), ("test_probabilities.csv", "predictions_sha256")]:
        digest = hashlib.sha256((results_dir / "final_cnn" / filename).read_bytes()).hexdigest()
        if digest != final[key]:
            raise ValueError(f"Final {filename} changed after scoring")
    if len(training["epochs"]) != plan["configuration"]["epochs"] or training["training_histories"] != 6500:
        raise ValueError("Final training did not follow the frozen full-data procedure")
    if any(epoch["training_examples"] != plan["training_examples"] for epoch in training["epochs"]):
        raise ValueError("Final training omitted supervised examples")
    if final["status"] != "complete" or final["test_histories"] != 900 or not math.isfinite(final["test_log_loss"]):
        raise ValueError("Final evaluation is incomplete or invalid")
    result["status"] = "final_pipeline_complete_pending_review"
    result["final_test_evaluation"] = {
        "test_log_loss": final["test_log_loss"], "test_histories": final["test_histories"],
        "training_histories": training["training_histories"], "training_examples": training["training_examples"],
        "training_device": training["device"], "training_seconds": training["training_seconds"],
        "source_file": "final_cnn/test_result.json", "selection_sha256": selection_hash,
        "interpretation": "Final refit on all training histories, scored once per held-out test history. Keep separate from validation table.",
    }
    for path in [final_path, training_path]:
        result["source_sha256"][str(path.relative_to(results_dir))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["before_final_selection"] = []
    result["remaining_review_steps"] = ["Review the frozen procedure and measured results", "Review and merge PR #7", "Complete report and presentation"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the model comparison and separate final evaluation from recorded results")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    summarize_models(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
