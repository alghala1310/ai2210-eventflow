"""Member 3: diagnostics of Maha's SAVED GRU futures; no training/generation.

Run from the repository root: uv run --no-sync python generation_diagnostics.py
Writes results/generation_result.json and results/generation_report.txt.
AI disclosure: OpenAI Codex assisted implementation, checks and interpretation.
Member 3 must review the code and follow the course/LMS disclosure requirements.
"""
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import platform
import random

import numpy as np
import scipy
from scipy.spatial.distance import jensenshannon

from eventflow_data import load_eventflow

SEED = 2210
MATCHED_REPEATS = 1000
SOURCE = Path("results/gru_result.json")


def ngram_counts(sequences, n):
    """Count within each continuation; exclude prefix and inter-sequence edges."""
    if n < 1:
        raise ValueError("n must be positive")
    return Counter(tuple(seq[i:i+n]) for seq in sequences
                   for i in range(len(seq) - n + 1))


def js_divergence(a, b):
    """Base-2 JSD in [0, 1]. scipy returns distance, so SQUARE it."""
    if not a or not b:
        raise ValueError("Both distributions need observations")
    keys = sorted(a.keys() | b.keys())
    p = np.array([a[k] for k in keys], dtype=float)
    q = np.array([b[k] for k in keys], dtype=float)
    # Normalize explicitly; missing categories are zero, without smoothing.
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def duplicate_rate(sequences):
    """Fraction of redundant copies beyond the first: (N - unique)/N."""
    if not sequences:
        raise ValueError("Need at least one sequence")
    return 1 - len({tuple(s) for s in sequences}) / len(sequences)


def longest_run(sequence):
    return max((sum(1 for _ in group) for _, group in groupby(sequence)), default=0)


def diversity(sequences):
    result = {"sequences": len(sequences), "duplicate_sequence_rate": duplicate_rate(sequences)}
    for n in [2, 3]:
        counts = ngram_counts(sequences, n)
        total = sum(counts.values())
        result[f"unique_{n}gram_count"] = len(counts)
        result[f"total_{n}grams"] = total
        result[f"unique_{n}gram_ratio"] = len(counts) / total if total else None
    pairs = ngram_counts(sequences, 2)
    result["adjacent_repeat_rate"] = sum(c for (a, b), c in pairs.items() if a == b) / sum(pairs.values())
    result["mean_longest_identical_run"] = float(np.mean([longest_run(s) for s in sequences]))
    return result


def divergences(real, generated):
    return {f"{n}gram_js_divergence_bits": js_divergence(ngram_counts(real, n), ngram_counts(generated, n))
            for n in [1, 2, 3]}


def sanity_checks():
    a, b = Counter({("A",): 2}), Counter({("B",): 3})
    assert np.isclose(js_divergence(a, a), 0)
    assert np.isclose(js_divergence(a, b), 1)  # disjoint distributions
    assert np.isclose(js_divergence(a, b), js_divergence(b, a))
    mixed = Counter({("A",): 1, ("B",): 1})
    assert np.isclose(js_divergence(a, mixed), 0.31127812445913283)
    assert ngram_counts([["A", "B"], ["C", "D"]], 2) == Counter({("A", "B"): 1, ("C", "D"): 1})
    assert not ngram_counts([["A", "B"], ["C", "D"]], 3)
    assert ngram_counts([["A", "A", "A", "A"]], 3) == Counter({("A", "A", "A"): 2})
    assert np.isclose(duplicate_rate([["A"], ["A"], ["B"]]), 1/3)
    assert duplicate_rate([["A"], ["B"]]) == 0
    x, y = [["A", "B", "A", "B"]], [["A", "A", "B", "B"]]
    assert js_divergence(ngram_counts(x, 1), ngram_counts(y, 1)) == 0
    assert js_divergence(ngram_counts(x, 2), ngram_counts(y, 2)) > 0
    assert longest_run(["A", "A", "B", "A"]) == 2
    d = diversity([["A"] * 4, ["A"] * 4])
    assert d["unique_2gram_ratio"] == 1/6 and d["unique_3gram_ratio"] == 1/4
    assert d["duplicate_sequence_rate"] == 0.5


def verify_saved_futures(record, prepared):
    g = record["generation"]
    examples = g["examples"]
    classes = list(prepared.class_names)
    assert record["class_order"] == classes and len(classes) == 14
    assert len(examples) == g["prefixes"] == 20
    assert g["samples_per_prefix"] == 5 and g["steps"] == 10
    assert len({e["sequence_id"] for e in examples}) == 20
    histories = {str(sid): group.event_type.tolist()
                 for sid, group in prepared.validation_histories.groupby("sequence_id")}
    context = record["selected_gru"]["context"]
    eligible = [sid for sid, seq in histories.items() if len(seq) >= context + g["steps"]]
    assert [e["sequence_id"] for e in examples] == random.Random(g["seed"]).sample(eligible, g["prefixes"])
    for e in examples:
        seq = histories[e["sequence_id"]]  # membership in the shared validation split
        cutoff = e["prefix_length"]
        assert cutoff == len(seq) - 10
        assert e["observed_context"] == seq[max(0, cutoff-context):cutoff]
        assert e["actual_future"] == seq[cutoff:]
        assert len(e["sampled_futures"]) == 5
        for future in [e["actual_future"]] + e["sampled_futures"]:
            assert len(future) == 10 and set(future) <= set(classes)
    return examples, classes


def select_examples(examples):
    """Deterministic illustrative cases, not a random or representative sample."""
    candidates = []
    for e in examples:
        real = e["actual_future"]
        for j, generated in enumerate(e["sampled_futures"]):
            a, b = ngram_counts([real], 2), ngram_counts([generated], 2)
            overlap = sum((a & b).values()) / sum((a | b).values())
            candidates.append(dict(sequence_id=e["sequence_id"], prefix_length=e["prefix_length"],
                                   sample_index_zero_based=j, observed_context=e["observed_context"],
                                   actual_future=real, generated_future=generated,
                                   bigram_multiset_jaccard=overlap,
                                   marginal_js_divergence_bits=js_divergence(ngram_counts([real], 1), ngram_counts([generated], 1)),
                                   real_longest_run=longest_run(real), generated_longest_run=longest_run(generated)))
    realistic = max((c for c in candidates if len(set(c["generated_future"])) >= 3),
                    key=lambda c: c["bigram_multiset_jaccard"])
    repetitive = max((c for c in candidates if c["sequence_id"] != realistic["sequence_id"]),
                     key=lambda c: (c["generated_longest_run"]-c["real_longest_run"], c["generated_longest_run"]))
    failure = max((c for c in candidates if c["sequence_id"] not in {realistic["sequence_id"], repetitive["sequence_id"]}),
                  key=lambda c: c["marginal_js_divergence_bits"])
    return {"locally_similar_ordering": realistic, "excess_repetition": repetitive,
            "composition_mismatch_to_observed_future": failure}


def main():
    sanity_checks()
    record = json.loads(SOURCE.read_text())
    prepared = load_eventflow()  # shared checks; never opens test labels
    examples, classes = verify_saved_futures(record, prepared)
    real = [e["actual_future"] for e in examples]
    generated = [s for e in examples for s in e["sampled_futures"]]
    observed = {"real": sorted({x for s in real for x in s}),
                "generated": sorted({x for s in generated for x in s})}
    full_js = divergences(real, generated)
    real_div, generated_div = diversity(real), diversity(generated)
    assert real_div["total_2grams"] == 180 and generated_div["total_2grams"] == 900
    assert real_div["total_3grams"] == 160 and generated_div["total_3grams"] == 800

    # One saved sample per prefix preserves the same prefix weights and event budget.
    # Repeated draws vary only the choice among five existing samples, not the data/model.
    rng = np.random.default_rng(SEED)
    matched_rows, first_indices = [], None
    for repeat in range(MATCHED_REPEATS):
        indices = rng.integers(0, 5, size=len(examples))
        if repeat == 0:
            first_indices = indices.tolist()
        subset = [e["sampled_futures"][int(i)] for e, i in zip(examples, indices)]
        matched_rows.append({**diversity(subset), **divergences(real, subset)})
    matched = {key: {"mean": float(np.mean([r[key] for r in matched_rows])),
                     "p05": float(np.quantile([r[key] for r in matched_rows], .05)),
                     "p95": float(np.quantile([r[key] for r in matched_rows], .95))}
               for key in matched_rows[0]}
    within_prefix = [{"sequence_id": e["sequence_id"],
                      "generated": diversity(e["sampled_futures"]),
                      "real_within_prefix_duplicate_rate": None}
                     for e in examples]
    duplicate_groups = {}
    for e in examples:
        for index, seq in enumerate(e["sampled_futures"]):
            duplicate_groups.setdefault(tuple(seq), []).append(
                dict(sequence_id=e["sequence_id"], sample_index_zero_based=index))
    duplicate_groups = [dict(events=list(seq), occurrences=origins)
                        for seq, origins in duplicate_groups.items() if len(origins) > 1]
    marginals = []
    rc, gc = ngram_counts(real, 1), ngram_counts(generated, 1)
    for event in classes:
        marginals.append(dict(event=event, real_count=rc[(event,)], generated_count=gc[(event,)],
                              real_fraction=rc[(event,)]/200, generated_fraction=gc[(event,)]/1000))
    distributions = {}
    for n in [2, 3]:
        a, b = ngram_counts(real, n), ngram_counts(generated, n)
        distributions[str(n)] = [dict(events=list(k), real_count=a[k], generated_count=b[k])
                                 for k in sorted(a.keys() | b.keys())]
    comparison = []
    for key in ["unique_2gram_ratio", "unique_3gram_ratio", "duplicate_sequence_rate",
                "adjacent_repeat_rate", "mean_longest_identical_run"]:
        comparison.append(dict(metric=key, real_20=real_div[key], generated_100=generated_div[key],
                               matched_generated_20_mean=matched[key]["mean"]))
    for key, value in full_js.items():
        comparison.append(dict(metric=key, real_20=0.0, generated_100=value,
                               matched_generated_20_mean=matched[key]["mean"]))
    result = dict(
        model="Maha's selected GRU saved continuations (not CNN)",
        source=str(SOURCE), selected_gru=record["selected_gru"], sampling_metadata={
            k:v for k,v in record["generation"].items() if k != "examples"},
        verification=dict(prefixes=20, real_continuations=20, generated_continuations=100,
                          samples_per_prefix=5, continuation_length=10, observed_context_length=32,
                          real_events=200, generated_events=1000, class_order=classes,
                          observed_event_classes=observed, saved_contexts_and_futures_match_validation=True,
                          prefix_selection_seed_reproduced=True, sanity_checks="passed"),
        marginal_analysis_audit="Reviewed README, GRU notebook/result and repository searches: training event-frequency EDA exists, but no generated-vs-real marginal JSD; computed here.",
        definitions=dict(
            js="JSD(P,Q) = [KL2(P||M)+KL2(Q||M)]/2, M=(P+Q)/2; base-2 bits, range 0..1. scipy jensenshannon returns sqrt(JSD), so its result is squared. No smoothing.",
            ngrams="Pooled joint n-gram frequency distributions over union support; not conditional transition rows. Only within-future n-grams; no prefix edge or unrelated boundary. Equal lengths and five samples each give equal prefix weights.",
            unique_ratio="Distinct observed n-gram types / total n-gram occurrences (pooled distinct-n); sample-size sensitive.",
            duplicates="(N - number of unique complete continuations)/N: excess-copy rate, not fraction belonging to duplicate groups. Equality compares event sequences, regardless of prefix.",
            within_prefix="Five generated sequences per prefix; real rate is null because one observed future cannot estimate within-prefix diversity.",
            matching="1000 draws with NumPy default_rng seed 2210; one of five saved samples uniformly chosen per prefix, giving 20 sequences/200 events per draw. Samples may recur across draws. No new generation.",
            intervals="5th/95th percentiles describe saved-sample selection variation ONLY, not confidence intervals or independent replications.",
            repetition="Adjacent repeat rate: identical neighboring events / all within-future pairs. Longest run: largest consecutive identical-event block, averaged over futures."),
        full_sample_divergences=full_js, real_diversity=real_div, generated_diversity=generated_div,
        matched_size=dict(seed=SEED, repetitions=MATCHED_REPEATS, first_draw_sample_indices=first_indices, metrics=matched,
                          fraction_draws_with_duplicates=float(np.mean([x["duplicate_sequence_rate"] > 0 for x in matched_rows]))),
        within_prefix=within_prefix, generated_duplicate_groups=duplicate_groups,
        mean_within_prefix_generated_duplicate_rate=float(np.mean([r["generated"]["duplicate_sequence_rate"] for r in within_prefix])),
        marginal_frequencies=marginals, ngram_counts=distributions, comparison=comparison,
        illustrative_examples=select_examples(examples),
        example_selection="Max bigram multiset Jaccard with corresponding real future among samples with >=3 event types; max excess longest run; max marginal JSD mismatch. Distinct prefixes, ties use saved order. Illustrative, not random; mismatch is not proof a future is impossible.",
        limitations=[
            "Only 20 held-out prefixes, one real future each, and 10 generated steps; uncertainty in real distributions is substantial, especially sparse trigrams.",
            "Prefixes are randomly selected eligible validation histories but cut at their last ten events, not random cutoffs; findings may reflect end-of-history behavior.",
            "Five samples sharing one prefix are dependent; 100 generated futures are not 100 independent histories. Matched resampling does not increase the 20-prefix evidence base.",
            "Marginals ignore order. Bigram/trigram JSD captures local joint frequencies and also depends on marginals; it does not isolate conditional ordering or establish long-range correctness.",
            "Ten-step runs/duplicates offer limited evidence about longer-range structure; no long-horizon, sensor, time-gap or system-rule validation was performed.",
            "Distinct-n and duplicates depend on sample size; compare matched-size results. One true future is not the full conditional distribution of plausible futures.",
            "Low duplication does not establish absence of memorization. No training-sequence similarity or membership analysis was performed.",
            "This analyzes existing GRU outputs only; it is not a CNN generation comparison or final test evaluation."],
        reproduce="uv run --no-sync python generation_diagnostics.py (repository root; existing data/ files for shared validation checks). No PyTorch/model execution required.",
        ai_assistance="OpenAI Codex assisted script, sanity checks, execution and interpretation. Member 3 must review and follow the course/LMS disclosure policy.",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        input_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [str(SOURCE), "EventFlow_GRU.ipynb", "eventflow_data.py", "results/baseline_result.json"]},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        retrained=False, new_sequences_generated=False, test_labels_accessed=False,
    )
    report = make_report(result)
    result["interpretation_report"] = report
    Path("results/generation_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    Path("results/generation_report.txt").write_text(report + "\n")
    print(report)


def make_report(r):
    lines = ["EventFlow: saved GRU generation diagnostics", r["reproduce"],
             "Verified: 20 validation prefixes; 20 real and 100 generated futures; 10 events each; 14 allowed classes.",
             "JSD below is divergence in bits (squared scipy distance), not distance.", "",
             f"{'Metric':36} {'Real (20)':>12} {'Generated (100)':>17} {'Matched gen (20), mean':>23}"]
    for row in r["comparison"]:
        lines.append(f"{row['metric']:36} {row['real_20']:12.6f} {row['generated_100']:17.6f} {row['matched_generated_20_mean']:23.6f}")
    lines += ["JSD rows compare generated with the 20 real futures; real-vs-self is zero by definition.",
              "Matched results: 1000 fixed-seed selections of one existing sample per prefix.",
              "Variation across selections (5th–95th percentiles; NOT confidence intervals):"]
    for key in ["unique_2gram_ratio", "unique_3gram_ratio", "duplicate_sequence_rate", "1gram_js_divergence_bits", "2gram_js_divergence_bits", "3gram_js_divergence_bits"]:
        s = r["matched_size"]["metrics"][key]
        lines.append(f"  {key}: {s['p05']:.6f}–{s['p95']:.6f}")
    lines.append(f"Matched draws containing any duplicate: {r['matched_size']['fraction_draws_with_duplicates']:.1%}; a zero 95th percentile can coexist with a positive mean.")
    lines.append(f"Mean within-prefix generated duplicate rate: {r['mean_within_prefix_generated_duplicate_rate']:.2%}; real comparison unavailable (one future/prefix).")
    shifts = sorted(r["marginal_frequencies"], key=lambda x: abs(x["generated_fraction"]-x["real_fraction"]), reverse=True)[:3]
    lines += ["", "Largest marginal differences (real -> generated):"]
    for s in shifts:
        lines.append(f"  {s['event']}: {s['real_fraction']:.1%} -> {s['generated_fraction']:.1%}")
    d = r["full_sample_divergences"]
    real, matched = r["real_diversity"], r["matched_size"]["metrics"]
    local = r["illustrative_examples"]["locally_similar_ordering"]
    same_counts = ngram_counts([local["actual_future"]], 2) == ngram_counts([local["generated_future"]], 2)
    ordering_note = ("The local-ordering example has identical bigram counts but a different complete sequence, illustrating how local counts can miss longer-range arrangement."
                     if same_counts and local["actual_future"] != local["generated_future"] else
                     "The local-ordering example illustrates local overlap; that alone does not establish longer-range correctness.")
    lines += ["", "Measured interpretation:",
              f"The event mixture is closer (marginal JSD {d['1gram_js_divergence_bits']:.4f}) than the local n-gram distributions (bigram {d['2gram_js_divergence_bits']:.4f}, trigram {d['3gram_js_divergence_bits']:.4f}).",
              f"At matched size, generated distinct-bigram/trigram means are {matched['unique_2gram_ratio']['mean']:.4f}/{matched['unique_3gram_ratio']['mean']:.4f}, versus real {real['unique_2gram_ratio']:.4f}/{real['unique_3gram_ratio']:.4f}. This does not suggest lower pooled local diversity in these saved samples; greater diversity is not automatically more realistic.",
              f"Adjacent repetition is similar: real {real['adjacent_repeat_rate']:.1%}, generated {r['generated_diversity']['adjacent_repeat_rate']:.1%}. Individual repetitive failures still occur.",
              f"There are {len(r['generated_duplicate_groups'])} duplicated complete-sequence group(s) among 100 samples. Within-prefix duplicate rate is {r['mean_within_prefix_generated_duplicate_rate']:.1%}; these findings do not test memorization.",
              ordering_note,
              "Interpretation: Marginal JSD measures event-mixture similarity, while bigram/trigram JSD adds local ordering information.",
              "Higher-order mismatches also reflect sparse real counts and marginal differences; no threshold here certifies realism.",
              "Use the matched distinct-n results for diversity: the raw 100-vs-20 ratios have different denominators and coverage.",
              "A repetitive future may be plausible when real sequences also repeat. A mismatch with one actual future is not necessarily an invalid alternative.", "",
              "Illustrative examples (selection rules and full observed contexts are saved in JSON):"]
    for label, e in r["illustrative_examples"].items():
        lines += [f"  {label}: {e['sequence_id']}, prefix length {e['prefix_length']}, saved sample index {e['sample_index_zero_based']} (zero-based)",
                  "    Last 5 observed: " + " -> ".join(e["observed_context"][-5:]),
                  "    Real: " + " -> ".join(e["actual_future"]),
                  "    Generated: " + " -> ".join(e["generated_future"]),
                  f"    Bigram overlap Jaccard={e['bigram_multiset_jaccard']:.3f}; longest runs real/generated={e['real_longest_run']}/{e['generated_longest_run']}; marginal JSD={e['marginal_js_divergence_bits']:.3f}"]
    lines += ["", "Limitations:"] + ["- " + x for x in r["limitations"]]
    lines += ["", "AI-use disclosure: " + r["ai_assistance"]]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
