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
