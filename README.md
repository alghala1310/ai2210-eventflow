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

PR #6 is merged, so the required CNN files are included on main. The development checkpoint and records are preserved.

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

## Model comparison and frozen final choice

| Model | Validation Log Loss | Observed context | Training budget | Recorded time |
| --- | --- | --- | --- | --- |
| Original logistic regression | 1.790722 | Current row with categorical/sensor fields | lbfgs, maximum 400 iterations | 12.3 s CPU preprocessing + fit |
| Logistic regression with recent counts | 1.672605 | Current row plus latest-10 event counts | lbfgs, maximum 400 iterations | 12.9 s CPU preprocessing + fit, excluding counts |
| GRU, 64 hidden units | 1.554933 | Latest 32 event identities | 2 epochs | Unrecorded |
| Causal temporal CNN, 64 channels | **1.546449** | Latest 32 event identities | 6 epochs | 234.7 s Apple MPS training only |

These four rows represent three model families. All validation scores cover the same 240,841 labeled event rows from held-out histories. CNN sequence-contract hashes and all recorded class orders agree with the shared data. The GRU notebook uses the shared loader, although its JSON does not store explicit sequence IDs.

The CNN had the lowest recorded validation Log Loss, improving on the GRU by 0.008484, about 0.546% relative. It was selected for the final run using validation evidence. The independent fresh-environment CPU review in PR #8 reproduced the original checkpoint's score within 5.6865e-10.

The CNN received six epochs and a broader checkpoint search, while the GRU received two epochs. CNN used Apple MPS and GRU used CPU. Their timing scopes differ, and GRU runtime was not recorded. This evidence cannot establish which deep model is faster, statistical significance, or an architecture-only advantage. Classical models also use sensor/context fields that the event-only temporal models omit.

The exact final configuration and full-training procedure were recorded in `results/final_cnn_selection.json` and committed before final training and test scoring. The final run uses a new random initialization and all 6,500 training histories for six fixed epochs. It uses final-epoch weights, with no validation checkpoint search during the full-data refit.

`summarize_models.py` writes `results/model_comparison.csv` and `results/model_comparison.json`, including settings, fingerprints, the independent checkpoint evidence, timing caveats, and the final result as a separate evaluation. Run it after the final pipeline to refresh the report table.

## Final CNN pipeline and measured test result

The fixed configuration uses 32-event context, 16-dimensional event embeddings, 64 channels, kernel width 3, dilations 1/2/4/8/16, Adam learning rate 0.001, batch size 256, six epochs, and seed 2210. Parameters are trained from scratch on all 1,197,463 next-event examples from the 6,500 training histories.

Run the complete pipeline from the repository root.

```sh
uv sync --locked
uv run --locked python run_final_cnn.py
uv run --locked python summarize_models.py
uv run --locked python verify_final_cnn.py
```

The pipeline stages can also be run individually.

```sh
uv run --locked python run_final_cnn.py --stage freeze
uv run --locked python run_final_cnn.py --stage train
uv run --locked python run_final_cnn.py --stage predict
uv run --locked python run_final_cnn.py --stage score
```

The frozen decision is validated against the recorded development results. Training always follows that decision. Prediction reuses Member 3's notebook helpers to create one probability vector at the last observed event of every test history. The 900 vectors are saved before the scoring stage opens `eventflow_test_labels.csv`. Scoring checks IDs and class order and matches answers by `sequence_id`.

**Measured final test Log Loss is 1.5021618141 across 900 held-out test histories.** The full-data refit completed all six epochs on Apple MPS, taking 191.98 seconds for training and checkpoint creation. The six recorded training losses and actual timing are in `training_result.json`.

Validation averages labeled event rows within held-out histories, while final test evaluation averages one next-event prediction per test prefix. The final refit also uses more training histories. Keep the two evaluation results clearly labeled in the report.

Saved final artifacts are listed below.

- `results/final_cnn_selection.json` contains the fixed settings, source fingerprints, selection rationale, and freeze timestamp.
- `results/final_cnn/model.pt` contains the final project-trained weights, configuration, class order, epoch, and frozen-decision fingerprint.
- `results/final_cnn/training_result.json` records all six epochs, coverage, seed, device, timing, and checkpoint fingerprint.
- `results/final_cnn/test_probabilities.csv` contains one row per test history and 14 probability columns in the frozen class order.
- `results/final_cnn/prediction_manifest.json` binds predictions to the checkpoint and records their save time before label scoring.
- `results/final_cnn/test_result.json` records the measured score, IDs/counts, input fingerprints, and the label-use chronology.
- `results/final_cnn/reproduction_check.json` records the CPU inference replay and independent negative-log-probability check. Run `verify_final_cnn.py` to repeat these checks without training or changing accepted weights and predictions.

The CPU replay reproduced final test Log Loss 1.5021618167, differing from the accepted Apple MPS result by 2.6120e-9. Its maximum probability difference was 4.1340e-7, within the predefined 1e-5 tolerance. This replay used the locked working environment; the separate development-checkpoint review above provides the fresh-environment evidence.

To reproduce training from raw project data in a separate output directory, use the following command.

```sh
uv run --locked python run_final_cnn.py --output-dir results/final_cnn_reproduction
```

For CPU-only execution, add `--device cpu`. The default uses Apple MPS when available and CPU otherwise. The actual device is recorded. Seeded runs can have small numerical differences across hardware, but the data, settings, and six-epoch procedure stay fixed.

Running the default command again reuses the verified accepted checkpoint and saved predictions and recomputes their score, checking that it agrees with the accepted result. Use the separate reproduction directory to train fresh weights. A lock protects each output directory from concurrent runs, and changed or incomplete artifacts are rejected.

For the oral exam, explain that freezing records the model and settings before final answers are read. Full-data refitting uses the training histories. Test labels are used only to calculate Log Loss after predictions have already been saved. Further model development should use training-data validation.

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

## Team responsibilities and completion checklist

The three-person team implemented the following model contributions. The remaining shared deliverables are the report, presentation, and final teammate review.

1. Member 1 owns shared data preparation, the classical baseline, and a bounded historical-feature experiment.
2. Member 2 owns a GRU sequence model trained from scratch and its tuning.
3. Member 3 owns a causal temporal convolutional model trained from scratch and its tuning.
4. Each member reviews another model, contributes one controlled ablation, and helps with error analysis.
5. Divide the generation study across the team. One person implements sampling, another computes frequency and transition diagnostics, and another measures diversity and checks representative examples.
6. Use prefixes cut from validation histories to retain real future continuations for generation analysis. The provided test-label file contains a next-event answer per history.
7. Completed in PR #7: freeze the CNN using validation, refit on all training histories, and score the saved predictions on the common test set.
8. Assemble the report and presentation together and verify reproduction from a fresh environment.

Keep raw CSVs in the ignored local `data/` directory. Publish project-specific files to the shared repository through reviewed pull requests. This workspace also contains unrelated lab work, so select the EventFlow files explicitly when preparing a commit.

## Member 3: causal CNN and generation diagnostics

The executed `EventFlow_CNN.ipynb` contains the architecture, sanity checks, four
experiments, learning curves and validation error analysis. Accepted measurements
are in `results/cnn_result.json`; the original two-epoch record is also preserved
in `results/cnn_initial_result.json`.

| CNN experiment | Channels | Context | Epochs | Validation Log Loss |
| --- | ---: | ---: | ---: | ---: |
| Archived initial run | 32 | 32 | 2 | 1.5900915836 |
| Longer training | 32 | 32 | 6 | 1.5547790976 |
| Wider CNN (selected, epoch 6) | 64 | 32 | 6 | 1.5464488881 |
| Matched context ablation | 64 | 1 | 6 | 1.8399156973 |

All use the shared history split and all 240,841 validation examples. The selected
weights are `results/cnn_wider_cnn_best.pt`. Initial model weights were not saved;
the notebook includes an explicit two-epoch reproduction recipe using the archived
configuration and fresh weights/optimizer. New training and re-evaluation outputs
go under `results/cnn_reproduction/`, preserving accepted records and checkpoints.
Seeds fix initialization/sampling but do not guarantee identical floating-point
results across devices or PyTorch versions.

### Environment and reproduction

Use Python 3.12.2 and the committed lockfile, including PyTorch 2.15.0.

```sh
uv sync --locked
uv run --locked jupyter lab
uv run --locked python verify_cnn_checkpoint.py
```

The independent CPU checkpoint review passed on all shared validation examples. Final training and test scoring are documented in the final pipeline section above.

In `EventFlow_CNN.ipynb`:

- **Evaluate the selected checkpoint without training:** run the Imports, Shared
  examples, and CausalCNN-definition cells, then Stage 3. Skip the smoke-test and
  training cells. This checks checkpoint integrity, reloads the selected weights
  in evaluation mode, and recomputes all validation predictions with gradients
  disabled. Loss agreement uses absolute tolerance `1e-5`. A new error-analysis
  record goes under `results/cnn_reproduction/`.
- **Reproduce the initial run only:** follow the final “Reproduce the archived
  initial two-epoch experiment” section, using `initial["configuration"]` and
  `run_experiment("initial_reproduction", ...)`. Compare final-epoch losses. The
  archived record is never overwritten.
- **Reproduce Stage 2:** run the notebook in order. The three six-epoch runs,
  selected checkpoint, comparison table and SVG go to `results/cnn_reproduction/`.
  Stage 3 deliberately evaluates the accepted checkpoint in `results/`.
- **Reusable final prediction helper:** the final helper builds one window ending at the
  last observed event per history and returns a DataFrame of 14 probability
  columns in the saved class order, indexed by sequence ID. It supports the 900
  test histories; its test-prediction call is commented out. The notebook helper does not open labels. The completed final training and scoring
  pipeline is documented above and reuses this helper.

`results/cnn_data_contract.json` fixes the original CSV fingerprints, history split,
counts and class order. Checkpoint hashes remain strict. Shared source-file hashes
are provenance warnings rather than fatal checks, so formatting or compatible
shared-code updates do not block evaluation; data/split changes still do.

### Saved-sequence generation diagnostics

```sh
uv run --locked python generation_diagnostics.py
```

This uses Maha's saved GRU samples in `results/gru_result.json`, verifies them
against shared validation histories, and writes `results/generation_result.json`
and `results/generation_report.txt`. It never trains a model or generates new
sequences. The report includes marginal/bigram/trigram **Jensen–Shannon divergence**
(base 2; squared SciPy distance), distinct-n ratios, duplicate rates, matched-size
comparisons and illustrative continuations. N-grams never cross continuation
boundaries. The 1,000 seeded matched draws select existing samples only; their
percentile ranges are not confidence intervals. There are only 20 prefixes and
10 future steps, and low duplication does not establish absence of memorization.

### Comparison and disclosure cautions

The current baseline scores 1.7907218431, the recent-10-count model 1.6726053341,
and Maha's selected GRU 1.5549330328. The selected CNN's 1.5464488881 is lower on the
same validation rows, but the CNN has six training epochs versus two for the GRU,
and the classical models use additional sensor/categorical features. Do not
attribute these differences solely to architecture or present them as test results.

OpenAI Codex assisted Member 3's code, checks, execution, explanations and cleanup.
All experiment scores are measured; no pretrained weights or external training
data were used. Verify the LMS AI-use rules, required disclosure wording/location,
and any prompt-log requirements before submission. Each member must understand
and defend their contribution. Keep datasets, environments, caches, `.DS_Store`
and local reproduction outputs out of the commit; include the accepted small
checkpoint files, records and executed notebook.
