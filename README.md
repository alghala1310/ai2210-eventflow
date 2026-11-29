# ai2210-eventflow

event-flow project

Predict a probability distribution over the next event in an observed system history. The primary metric is multiclass log loss.

## Run the baseline

Use Python 3.12.2 and uv. From this folder, run the following commands.

```sh
uv sync --locked
uv run --locked jupyter lab
```

Place the three course files in local `data/`.

- `eventflow_train.csv`
- `eventflow_test.csv`
- `eventflow_test_labels.csv`

Open `EventFlow_baseline.ipynb`, select the project Python kernel, and run all cells.

The notebook uses the professor's categorical and numeric features, preprocessing, logistic-regression settings, and 80/20 sequence split with seed 2210. It checks row ordering, duplicate event indices, and sequence overlap before fitting.

The default `RUN_FINAL_TEST = False` keeps final refitting and test scoring disabled. The test answer file is loaded only when this flag is enabled after the team freezes model choices. The original template loads and displays test answers early. This adaptation moves that loading into final evaluation.

The executed notebook contains the outputs. `results/baseline_result.json` records measured validation log loss, feature lists, split membership, input fingerprints, package versions, runtime, and convergence warnings.

The supplied baseline achieved validation log loss 1.7907218431 on 240,841 rows from 1,300 validation histories. It fitted on 956,622 rows from 5,200 histories and converged in 86 solver iterations. Final test evaluation remains disabled.

The template's validation score averages all labeled event rows in held-out histories. Test scoring uses one cutoff per history. Keep this distinction in mind when comparing scores.

The supplied `template.ipynb` targets Python 3.13 in its metadata. This project uses the previously verified Python 3.12.2 environment recorded in `.python-version` and `uv.lock`.

## Shared data for all three members

Run the data checks from the repository root after downloading the two history CSVs into local `data/`.

```sh
uv run --locked python eventflow_data.py
```

The loader checks both files against the SHA-256 fingerprints from the measured baseline, orders events by sequence and event index, validates timestamps and duplicate indices, and uses the exact saved split. Expected counts are 5,200 training histories with 956,622 labeled examples, 1,300 validation histories with 240,841 examples, and 900 test histories. It leaves the test-label file unopened.

Use the same loader in the classical, GRU, and temporal CNN code.

```python
from eventflow_data import EventWindows, load_eventflow

prepared = load_eventflow()
train_rows = prepared.examples("train")
validation_rows = prepared.examples("validation")
feature_cols = prepared.categorical_features + prepared.numeric_features

train_windows = EventWindows(prepared.train_histories, prepared.class_names, context_length=32)
validation_windows = EventWindows(prepared.validation_histories, prepared.class_names, context_length=32)
tokens, target_id, length = train_windows[0]
```

- Classical models use `feature_cols` and the string `target`. The extra `target_id` column is also an answer and must stay outside model inputs.
- Temporal windows return `(tokens, target_id, length)`. Each includes at most the latest 32 observed events, ending at the current event, and predicts the event immediately after it. Windows remain within one history. Every labeled baseline row has a corresponding window in the same order.
- Input event token IDs are 1 through 14. Zero is reserved for padding. Output class IDs are 0 through 13 in `prepared.class_names` order. Input token IDs and output class IDs differ by one.
- Windows are padded on the right. The last real event is at `length - 1`. A GRU should use packed sequences or gather its output at that position. A CNN should use causal convolutions and take its prediction at that position. Mask padding appropriately.
- Windows are built on demand, so the helper avoids materializing every context window in memory. It uses NumPy and pandas and introduces no deep-learning dependency. PyTorch can wrap this sequence with a DataLoader after the team adds its training environment.
- The returned history frames preserve observed numeric and categorical columns for later feature engineering. Initial temporal windows contain event identities only. This is a proposed starting representation for the two deep models and supports generation without future sensor readings.
- Keep validation histories independent. Train imputers, scalers, vocabularies for other categorical features, and model weights using fitting histories only.
- Keep class-probability columns in `prepared.class_names` order, and evaluate the same validation examples. Document any sampling or alternative prefix-based evaluation separately.
- The loader returns raw observed test histories for eventual final prediction. Target creation accepts the training and validation splits only.

The shared loader was introduced separately from the historical-feature experiment. Each member should run the check above and explain the split, target construction, and token conventions before using the helper.

## Historical-feature experiment

Reproduce the two-run comparison from the repository root.

```sh
uv run --locked python eventflow_count_experiment.py
```

For each row, add 14 numerical features counting occurrences of each event type in the latest ten observed events of that history, including the current event. If fewer than ten events have been observed, use the available events. Counts reset at every sequence boundary. The target remains the next event.

The script recomputes the current-row baseline and fits a second model with the count features added. Both runs use the same 956,622 training rows from 5,200 histories and 240,841 validation rows from 1,300 histories, with the shared class order. Logistic regression uses C=1, solver=lbfgs, and max_iter=400. Both runs use most-frequent categorical imputation, one-hot encoding, median numerical imputation, and standardization fitted on training rows only. The count features pass through that same numerical preprocessing. The only experimental change is the additional feature group.

| Model | Validation log loss | Solver iterations |
| --- | --- | --- |
| Current-row logistic regression | 1.7907218431 | 86 |
| Current row plus latest-10 event counts | 1.6726053341 | 88 |

Both runs converged without convergence warnings. The recomputed baseline exactly matched the original stored score. Counts reduced log loss by 0.1181165090, a relative reduction of 6.5960% on this validation split. This is a feature-group ablation with one fixed window length. It has not established the best history length or performance on unseen test labels.

Measured scores, settings, data fingerprints, split-record fingerprint, package versions, runtime, and solver status are saved in `results/recent_10_counts_result.json`. A compact table is saved in `results/recent_10_counts_comparison.csv`. The script leaves test labels unopened and never fits on validation histories.

For the oral exam, explain the following points.

1. The hypothesis was that recent event composition provides predictive context beyond the current row.
2. The count of TEMP_WARNING, for example, tells the model how often that warning appeared in the recent observed history.
3. The current event is available at prediction time, so including it in the ten-event window is valid. The following target event is excluded.
4. Each history has its own rolling window. Counts use event identities only, and the class vocabulary comes from training histories.
5. The controlled comparison holds data, validation examples, model settings, and preprocessing rules fixed while adding this one feature group.
6. The measured result supports using recent history on this split. Counts discard exact ordering and timing, and early-history counts also reflect the number of available events. Sequence models may use information that these counts discard.

The reusable `recent_event_counts` function preserves input row alignment and uses event-index ordering within a history. Its checks were exercised against an independent small-data reference, including shuffled rows, early histories, sequence boundaries, future-event changes, and target-column changes. The full-data run also verifies that count totals equal the number of available events capped at ten.

## Generation-frequency analysis

Member 1's analysis uses the saved GRU rollouts in `results/gru_result.json`. It verifies all 20 prefixes belong to the saved validation histories, checks their observed contexts and real futures against the course data, and checks sample lengths and class membership. Observed prefix events are excluded from the frequency counts.

Reproduce the analysis and charts from the repository root using the locked environment and the local course history CSVs.

```sh
uv sync --locked
uv run --locked python eventflow_generation_frequencies.py
```

The source contains 20 real continuations of 10 events each, giving 200 real events. There are five generated continuations per prefix, giving 100 generated continuations and 1,000 generated events. Each source is normalized separately to event-frequency probabilities. Equal continuation lengths and sample counts give every prefix equal weight within each source.

The measured **Jensen-Shannon divergence is 0.0242069685 bits** using base-2 logarithms. This is the squared value returned by SciPy's `jensenshannon` distance function. Divergence ranges from zero for identical distributions to one bit for disjoint distributions. Zero-frequency classes need no added smoothing for this calculation.

| Event | Real frequency | Generated frequency | Generated minus real |
| --- | --- | --- | --- |
| VIBRATION_WARNING | 7.0% | 11.2% | +4.2 percentage points |
| EMERGENCY_STOP | 1.0% | 3.9% | +2.9 percentage points |
| RECOVERY | 36.5% | 32.7% | -3.8 percentage points |
| SENSOR_RESET | 5.0% | 1.6% | -3.4 percentage points |
| MAINTENANCE_CHECK | 14.5% | 12.1% | -2.4 percentage points |

The rollouts preserve RECOVERY as the most frequent event, while producing more VIBRATION_WARNING and EMERGENCY_STOP events and fewer RECOVERY and SENSOR_RESET events than the sampled real futures. These are descriptive findings for the saved prefixes. The evaluation covers only 20 distinct histories, multiple generated samples share each prefix, and both empirical distributions have sampling variability. No statistical-significance claim or universal quality threshold is assigned.

![Real and generated event-frequency comparison](results/gru_event_frequencies.svg)

The complete per-class count and frequency table is in `results/gru_event_frequencies.csv`. The metric, source and split fingerprints, verification results, differences, versions, and limitations are recorded in `results/gru_frequency_analysis.json`. Figures are saved as SVG and PNG for the report and presentation. Matplotlib is included in the dependency file and lock for reproduction.

For the oral exam, explain the following steps.

1. Check that every prefix belongs to the held-out validation histories and that its saved real continuation is correct.
2. Count event identities in the real and sampled future continuations. Keep the observed context outside the counts.
3. Divide each class count by its source's total, so 200 real events and 1,000 generated events can be compared as percentages.
4. Calculate base-2 Jensen-Shannon divergence between those probability distributions. Distinguish divergence from its square-root distance.
5. Describe the largest overproduced and underproduced events using percentage-point differences.
6. Explain that this diagnostic measures marginal frequencies. Member 3's event-ordering and diversity analyses are needed to assess other aspects of generation quality.

## PyTorch setup and independent CNN review

The shared environment includes `torch==2.15.0`, matching the version used for the team's deep models. Install the committed environment with `uv sync --locked`. The existing Matplotlib dependency and all previously locked package versions are retained.

This setup and review contribution is separate from Member 3's CNN contribution in PR #6. The review used the selected CNN files from commit `0891a89e0148e3b1ea73e23ffbf9d4953db47ec0`.

### Reproduce the checkpoint review

With the CNN notebook, result/contract JSON files, and selected checkpoint supplied by PR #6 available in the working copy, run the following commands.

```sh
uv sync --locked
uv run --locked python verify_cnn_checkpoint.py
```

Before PR #6 is merged, obtain those CNN files from that contribution. This setup contribution leaves the model files and weights with their original author.

The verifier reads only the `CausalCNN` class definition from the notebook and loads the selected weights on CPU using `weights_only=True`. It checks checkpoint integrity, data/split compatibility, targets, class order, probability validity, and complete validation coverage. It compares PyTorch cross-entropy with a separate scikit-learn Log Loss calculation and checks that model parameters stay unchanged.

### Measured fresh-environment result

A newly created Python 3.12.2 virtual environment was installed from the updated lockfile, with system site packages disabled and PyTorch loaded from that environment.

| Check | Result |
| --- | --- |
| Validation examples | 240,841 |
| Original recorded Log Loss on Apple MPS | 1.5464488880922003 |
| Independent CPU Log Loss | 1.5464488886608527 |
| Absolute difference | 5.6865e-10 |
| Predefined absolute tolerance | 1e-5 |
| Outcome | Passed |

Evidence and source/lockfile fingerprints are recorded in `results/cnn_checkpoint_review.json`. The tolerance allows small CPU-versus-MPS numerical differences. The evaluation used the saved weights. Model training and test evaluation remain separate steps.

## Draft model comparison and provisional recommendation

This comparison brings together Member 1's classical experiments, Member 2's GRU results, and Member 3's saved CNN results. PR #8 has supplied the shared PyTorch setup and a successful independent fresh-environment checkpoint review. The comparison remains a draft pending PR #6's merge and team agreement. The reviewed CNN result files are unchanged at PR #6 commit `52d3daf31c5c871ca0eed52d71d06d1eb0ca693b`.

| Model | Validation log loss | Observed context | Training budget | Recorded time |
| --- | --- | --- | --- | --- |
| Original logistic regression | 1.790722 | Current row | lbfgs, maximum 400 iterations | 12.3 s CPU preprocessing + fit |
| Logistic regression with counts | 1.672605 | Latest 10 event counts + current row | lbfgs, maximum 400 iterations | 12.9 s CPU preprocessing + fit, excluding count construction |
| GRU, 64 hidden units | 1.554933 | Latest 32 event identities | 2 epochs | Unrecorded |
| Causal temporal CNN, 64 channels | **1.546449** | Latest 32 event identities | 6 epochs | 234.7 s Apple MPS training only |

These four rows represent three model families. The two logistic rows share the same modeling approach. Lower multiclass log loss means more probability was assigned to the true next events on average. All reported evaluations cover 240,841 labeled validation rows. The CNN split-contract hashes match the exact baseline training and validation history assignments, and all recorded class orders agree. The GRU notebook uses the shared loader, although its result JSON does not store explicit sequence IDs.

**Provisional recommendation.** The selected CNN has the lowest recorded validation log loss. Its loss is 0.008484 lower than the selected GRU, about a 0.546% relative reduction. Recommend it as the candidate final predictive model, subject to PR #6's merge and the team's review. Independent CPU checkpoint reproduction has passed, measuring 1.5464488886608527 against the recorded 1.5464488880922003 across all 240,841 validation examples. The difference is 5.6865e-10. This comparison itself does not freeze model choices or perform test evaluation.

Important differences to explain in the report and presentation follow.

- The logistic models use the current event, categorical context, and sensor readings. The two deep models use event identities only.
- The CNN received six epochs, compared with two for the GRU. The CNN selected its checkpoint across two full-context configurations and their six epochs. The GRU compared two hidden sizes at the end of two epochs. These are different training and model-selection budgets.
- The CNN used Apple GPU acceleration through MPS, while the GRU used CPU. The recorded times also cover different operations. The GRU runtime is absent from its saved result. This evidence cannot establish which deep architecture is faster.
- The selected CNN's training-only time is 234.7 seconds. Its recorded experiment time, including per-epoch validation and checkpoint writes, is 248.4 seconds. Both exclude setup and subsequent checkpoint verification. Neither number includes the other CNN tuning/ablation runs.
- The small CNN-GRU gap is measured on one validation split and seed. The evidence does not establish statistical significance or isolate an architecture-only effect.

Rebuild the comparison from the saved records using the following command after PR #6 supplies `results/cnn_result.json` and `results/cnn_data_contract.json`.

```sh
uv run --locked python summarize_models.py
```

Before PR #6 is merged, run the command in a working copy that also contains those two CNN metadata files from the source snapshot above. They are supplied by Member 3's PR. This comparison PR adds no duplicate CNN records or weights. Building this table requires JSON records only and does not train models or load checkpoints.

The table is saved in `results/model_comparison.csv`. The full settings, source-file fingerprints, independent-checkpoint evidence, compatibility checks, timing definitions, caveats, and pending selection steps are saved in `results/model_comparison.json`. If Member 3 changes the CNN results, regenerate this comparison and review the recommendation again.

The shared dependency setup and independent checkpoint check are complete in PR #8. Before the final evaluation, merge the CNN contribution, agree on the selected model and final-training procedure, and record the frozen settings. Then evaluate on the common test set. Explain this validation-based decision process in the report and presentation.

## Confirmed course checklist

Source materials are the course `AI2210 - Project.pdf` and `template.ipynb`.

- Compare at least three genuinely different approaches, including one classical approach and two deep architectures.
- Train all learned parameters from scratch using project training data. The brief prohibits pretrained weights, embeddings, external learned-model APIs, and unapproved external training data.
- Investigate features and representations. Explain improvements and unsuccessful changes.
- Use consistent training-data validation for tuning and model selection. Fit learned preprocessing on the fitting portion only.
- Include controlled ablations and an error analysis.
- Generate multiple sampled, multi-step continuations from held-out prefixes. Greedy decoding alone is insufficient.
- Compare generated continuations against real held-out futures using at least three complementary quantitative diagnostics. Include an event-ordering diagnostic and diversity or memorization analysis.
- If future sensor measurements are required by the predictive model, use a reduced event/time model for rollouts or explicitly model future measurements. Real future sensor readings cannot be supplied to generated steps.
- Submit a 5–8-page PDF report, excluding cover and references, plus the Git repository URL. The cover includes team and student names.
- Include reproducible code, a README, dependency file, and experiment records in the repository. Give teaching staff access.
- Include generation examples and quantitative findings in the presentation. Every student must understand the complete pipeline for the individual oral exam.
- Check the course AI-use policy and make any required disclosures. Contributions and experiment records must accurately reflect the work performed.

The PDF specifies report 20%, team presentation 30%, individual oral exam 40%, and code/reproducibility 10%. It gives no calendar deadline or exam dates. Check the LMS for scheduling.

## Proposed next steps

These architecture and ownership choices are a starting proposal for a three-person team.

1. Member 1 owns shared data preparation, the classical baseline, and a bounded historical-feature experiment.
2. Member 2 owns a GRU sequence model trained from scratch and its tuning.
3. Member 3 owns a causal temporal convolutional model trained from scratch and its tuning.
4. Each member reviews another model, contributes one controlled ablation, and helps with error analysis.
5. Divide the generation study across the team. One person implements sampling, another computes frequency and transition diagnostics, and another measures diversity and checks representative examples.
6. Use prefixes cut from validation histories to retain real future continuations for generation analysis. The provided test-label file contains a next-event answer per history.
7. Freeze model choices using validation results, refit as appropriate, and then evaluate on the common test set.
8. Assemble the report and presentation together and verify reproduction from a fresh environment.

Keep raw CSVs in the ignored local `data/` directory. Publish project-specific files to the shared repository through reviewed pull requests. This workspace also contains unrelated lab work, so select the EventFlow files explicitly when preparing a commit.
