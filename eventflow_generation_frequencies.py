import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import jensenshannon

from eventflow_data import load_eventflow


def collect_event_counts(record: dict, validation_histories: pd.DataFrame, class_names: tuple[str, ...]):
    if tuple(record["class_order"]) != class_names:
        raise ValueError("Rollout class order differs from the shared training vocabulary")
    generation = record["generation"]
    for field in ["prefixes", "samples_per_prefix", "steps"]:
        if type(generation[field]) is not int or generation[field] <= 0:
            raise ValueError(f"Generation {field} must be a positive integer")
    examples = generation["examples"]
    if len(examples) != generation["prefixes"]:
        raise ValueError("Saved prefix count disagrees with the generation settings")
    sequence_ids = [example["sequence_id"] for example in examples]
    if len(set(sequence_ids)) != len(sequence_ids):
        raise ValueError("Each evaluated prefix must come from a distinct held-out history")
    if not set(sequence_ids).issubset(set(validation_histories["sequence_id"])):
        raise ValueError("Generation prefixes must belong to the saved validation split")
    selected = validation_histories[validation_histories["sequence_id"].isin(sequence_ids)]
    histories = {
        sequence_id: group.sort_values("event_index")["event_type"].tolist()
        for sequence_id, group in selected.groupby("sequence_id", sort=False)
    }
    context_length = record["selected_gru"]["context"]
    if type(context_length) is not int or context_length <= 0:
        raise ValueError("Selected context length must be a positive integer")
    class_to_id = {name: index for index, name in enumerate(class_names)}
    real_counts = np.zeros(len(class_names), dtype=np.int64)
    generated_counts = np.zeros(len(class_names), dtype=np.int64)
    for example in examples:
        cutoff = example["prefix_length"]
        history = histories[example["sequence_id"]]
        if type(cutoff) is not int or cutoff <= 0 or cutoff + generation["steps"] > len(history):
            raise ValueError("Prefix cutoff does not leave the declared real continuation")
        if example["observed_context"] != history[:cutoff][-context_length:]:
            raise ValueError("Saved observed context disagrees with the course history")
        if example["actual_future"] != history[cutoff:cutoff + generation["steps"]]:
            raise ValueError("Saved real continuation disagrees with the course history")
        sampled = example["sampled_futures"]
        if len(sampled) != generation["samples_per_prefix"]:
            raise ValueError("A prefix has the wrong number of sampled continuations")
        for future, counter in [(example["actual_future"], real_counts)] + [
            (future, generated_counts) for future in sampled
        ]:
            if len(future) != generation["steps"]:
                raise ValueError("A continuation has the wrong length")
            if set(future) - set(class_names):
                raise ValueError("A continuation contains an unknown event")
            for event in future:
                counter[class_to_id[event]] += 1
    return real_counts, generated_counts


def frequency_comparison(real_counts: np.ndarray, generated_counts: np.ndarray, class_names: tuple[str, ...]):
    real_counts = np.asarray(real_counts, dtype=float)
    generated_counts = np.asarray(generated_counts, dtype=float)
    expected_shape = (len(class_names),)
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("Event classes must be nonempty and unique")
    for counts in [real_counts, generated_counts]:
        if counts.shape != expected_shape or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Counts must be finite, nonnegative, and aligned to the class vocabulary")
        if (counts % 1 != 0).any() or counts.sum() <= 0:
            raise ValueError("Counts must be integers with a positive total")
    real_frequency = real_counts / real_counts.sum()
    generated_frequency = generated_counts / generated_counts.sum()
    divergence = float(jensenshannon(real_frequency, generated_frequency, base=2) ** 2)
    table = pd.DataFrame({
        "event_type": class_names,
        "real_count": real_counts.astype(np.int64),
        "generated_count": generated_counts.astype(np.int64),
        "real_frequency": real_frequency,
        "generated_frequency": generated_frequency,
        "generated_minus_real_percentage_points": 100 * (generated_frequency - real_frequency),
    })
    return table, divergence


def save_chart(table: pd.DataFrame, divergence: float, settings: dict, output: Path) -> None:
    matplotlib.rcParams["svg.hashsalt"] = "eventflow-frequency-chart"
    ordered = table.sort_values("real_frequency", kind="stable")
    positions = np.arange(len(ordered))
    fig, axis = plt.subplots(figsize=(12, 9))
    real_bars = axis.barh(positions - 0.18, ordered["real_frequency"], height=0.34,
                          color="#2563a6", label=f"Real futures ({int(table['real_count'].sum())} events)")
    generated_bars = axis.barh(positions + 0.18, ordered["generated_frequency"], height=0.34,
                               color="#d48619", label=f"Generated futures ({int(table['generated_count'].sum())} events)")
    axis.set_yticks(positions, ordered["event_type"].str.replace("_", " "))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    maximum = max(table["real_frequency"].max(), table["generated_frequency"].max())
    axis.set_xlim(0, maximum * 1.20)
    axis.set_xlabel("Share of continuation events")
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.bar_label(real_bars, labels=[f"{value:.1%}" for value in ordered["real_frequency"]], padding=3, fontsize=8)
    axis.bar_label(generated_bars, labels=[f"{value:.1%}" for value in ordered["generated_frequency"]], padding=3, fontsize=8)
    axis.legend(loc="lower right", frameon=True)
    fig.suptitle("GRU continuations | real and generated event frequencies", fontsize=15, fontweight="bold")
    axis.set_title(f"{settings['prefixes']} validation prefixes | {settings['samples_per_prefix']} samples per prefix | {settings['steps']} events per continuation",
                   fontsize=10, pad=14)
    fig.text(0.5, 0.035, f"Jensen-Shannon divergence = {divergence:.6f} bits (base 2, lower is closer)", ha="center", fontsize=10)
    fig.text(0.5, 0.012, "Event-frequency comparison across the saved prefixes. Ordering and diversity require separate diagnostics.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(output / "gru_event_frequencies.svg", metadata={"Date": None})
    fig.savefig(output / "gru_event_frequencies.png", dpi=160)
    plt.close(fig)


def run_analysis(input_path: str, data_dir: str, split_path: str, output_dir: str) -> dict:
    source = Path(input_path)
    record = json.loads(source.read_text())
    prepared = load_eventflow(data_dir, split_path)
    real_counts, generated_counts = collect_event_counts(record, prepared.validation_histories, prepared.class_names)
    table, divergence = frequency_comparison(real_counts, generated_counts, prepared.class_names)
    generation = record["generation"]
    overproduced = table[table["generated_minus_real_percentage_points"] > 0].nlargest(3, "generated_minus_real_percentage_points")
    underproduced = table[table["generated_minus_real_percentage_points"] < 0].nsmallest(3, "generated_minus_real_percentage_points")
    baseline = json.loads(Path(split_path).read_text())
    result = {
        "analysis": "gru_continuation_event_frequencies",
        "source_file": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "split_record": str(split_path),
        "split_record_sha256": hashlib.sha256(Path(split_path).read_bytes()).hexdigest(),
        "data_sha256": baseline["data_sha256"],
        "class_order": prepared.class_names,
        "generation_seed": generation["seed"],
        "prefixes": generation["prefixes"],
        "samples_per_prefix": generation["samples_per_prefix"],
        "continuation_length": generation["steps"],
        "real_events": int(real_counts.sum()),
        "generated_events": int(generated_counts.sum()),
        "jensen_shannon_divergence_bits": divergence,
        "metric_definition": "Half KL(real || midpoint) plus half KL(generated || midpoint), base 2. This is the squared scipy Jensen-Shannon distance.",
        "aggregation": "Pool continuation events within each source, then normalize each source separately. Equal lengths and sample counts give each prefix equal weight within each source.",
        "most_overproduced": overproduced.to_dict(orient="records"),
        "most_underproduced": underproduced.to_dict(orient="records"),
        "event_frequencies": table.to_dict(orient="records"),
        "source_checks": {"validation_membership": True, "real_futures_match_course_data": True,
                          "observed_contexts_match_course_data": True, "sample_lengths_and_classes": True},
        "limitations": [
            f"Only {generation['prefixes']} distinct held-out histories are represented in the supplied rollout file.",
            "Multiple samples share each prefix and should not be treated as independent histories.",
            "Finite real and generated samples introduce sampling variability. No significance claim or universal quality threshold is assigned.",
            "Marginal event frequencies do not measure event ordering, long-range structure, diversity, or memorization.",
        ],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_chart(table, divergence, generation, output)
    table.to_csv(output / "gru_event_frequencies.csv", index=False)
    destination = output / "gru_frequency_analysis.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Compared {result['real_events']} real events with {result['generated_events']} generated events")
    print(f"Jensen-Shannon divergence {divergence:.8f} bits")
    print(table.to_string(index=False))
    print(f"Saved analysis and charts in {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved GRU rollouts with real held-out event frequencies")
    parser.add_argument("--input", default="results/gru_result.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-path", default="results/baseline_result.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run_analysis(args.input, args.data_dir, args.split_path, args.output_dir)


if __name__ == "__main__":
    main()
