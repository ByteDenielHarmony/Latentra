# Latentra

Exploring simulated manufacturing control measurements from Kaggle’s
[Tabular Playground Series – July 2022](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/data).

## Submission and defense

- [Slovak CRISP-DM report (PDF)](reports/submission/main.pdf) with the model comparison and deployment rationale.
- [Slovak defense slides (PDF)](reports/submission/slides.pdf).
- [LaTeX sources](reports/submission/). Fill in both team names in `reports/submission/metadata.tex` before handing in the PDFs.

To rebuild both PDFs, run from `reports/submission/` with [Tectonic](https://tectonic-typesetting.github.io/):

```sh
tectonic main.tex
tectonic slides.tex
```

The figures are read from `reports/figures/`. Submit the report with the Python
source and environment files; the Kaggle CSVs and locally fitted artifacts are
reproducible using the commands below.

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from the repository root:

```sh
uv sync --locked
uv run python --version
```

This creates `.venv` with Python 3.13 and the dependencies in `uv.lock`.

## Competition data

Sign in to Kaggle and accept the [competition rules](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/rules).
For authenticated access, generate a token in [Kaggle settings](https://www.kaggle.com/settings/api)
and save it outside the repository in `~/.kaggle/access_token`, or set the
`KAGGLE_API_TOKEN` environment variable. Then run:

```sh
uv run python scripts/download_data.py
```

The downloader checks `data/tabular-playground-series-jul-2022/` for `data.csv`
and `sample_submission.csv`. It skips valid files and downloads missing or
incomplete files to temporary storage before replacing them. Both local CSVs
are ignored by Git. Use `data.csv` for analysis; `sample_submission.csv` shows
the expected output format and does not contain observed control states.

## Milestone 1: reproduce the exploratory analysis

Once the CSVs are present, run from the repository root (no token required):

```sh
uv run --locked python -m latentra.explore
```

The command writes two training-set tables to `reports/tables/`, two PNG figures
to `reports/figures/`, and the ordered train/validation/test IDs to the local,
Git-ignored `artifacts/milestone-1/split_ids.csv`. Use the original CSV order to
reproduce the split. The [English report](reports/report.en.md) and its
[Slovak translation](reports/report.sk.md) reference the same outputs.

## Milestone 2: reproduce the review-budget baseline

```sh
uv run --locked python -m latentra.baseline
uv run --locked python -m unittest discover -s tests
```

The first command reconstructs the same split (and verifies the saved IDs if present).
It writes `reports/tables/feature_relevance.csv` from training data and
`reports/tables/baseline_comparison.csv` from validation data. Each rule selects
exactly 1,568 validation IDs for remeasurement; score ties use the same seeded
shuffle of sorted IDs. The final test set is reserved for model evaluation.

## Milestone 3: reproduce the classifier comparison

```sh
uv run --locked python -m latentra.prediction
```

The command tunes logistic regression, a decision tree and a random forest on
the original training rows with three stratified folds. Validation selects the
method; all tuned classifiers and the fixed baseline are then reported on test.
`reports/tables/classifier_tuning.csv` contains the tried parameter settings and
fold-averaged recall at the 10% budget. `classifier_comparison.csv` contains the
train/validation/test metrics and confusion counts (`tn`, `fp`, `fn`, `tp`).
The selection record and winning fitted classifier are saved locally under
`artifacts/milestone-3/`.

After saving the results, training exports `reports/figures/classifier_comparison.png`
and opens a Matplotlib window on graphical desktops. Switch between Train,
Validation and Test with the buttons; click a method's bar to inspect its
confusion matrix. To reopen the viewer using the saved CSV:

```sh
uv run --locked python -m latentra.prediction_viewer
```

Append `--no-show` to either command for export without a window.

## Milestone 4: operating profiles

```sh
uv run --locked python -m latentra.clustering
uv run --locked python -m latentra.cluster_viewer
```

The first command screens K-Means and Gaussian mixtures for 2–10 profiles,
refits the selected models, exports report tables and figures, and opens the
viewer. The second reopens the saved comparison without refitting. Use left/right
arrows or Previous/Next to switch methods in both panels; the 2D PC1–PC2 plot
and rotatable 3D plot show the same points with the same colors. Both commands accept
`--no-show` for headless figure export.

`reports/tables/cluster_screen.csv` records resampling diagnostics, and
`cluster_profiles.csv` describes the final validation groups. Local models, the
scaler, PCA, variance ratios and ID-keyed validation assignments are under
`artifacts/milestone-4/`. The viewer discovers `cluster_*` assignment columns
in `validation.csv`; IDs in the legend belong to the indicated method.

## Milestone 5: consensus and surrogate fidelity

With the Milestone 4 artifacts present, run:

```sh
uv run --locked python -m latentra.consensus --no-show
```

This fits a four-cluster K-Means voter, matches its IDs to the saved GMM on
training rows, and evaluates a five-outcome decision tree against their votes.
`reports/tables/consensus_*.csv` and `surrogate_*.csv` contain the training overlap,
coverage by GMM profile, tuning, fidelity, confusion counts (`-1` = uncertain),
and batch timings. Timings depend on the machine. The voter models, training
alignment, surrogate, and validation votes are saved in `artifacts/milestone-5/`.

Omit `--no-show` to open the linked 2D/3D plots after the run, or reopen with
`uv run --locked python -m latentra.cluster_viewer`. The four views are the
original K-Means, GMM, aligned four-cluster K-Means voter, and consensus.
Gray crosses mean disagreement; the coverage in the title uses all validation rows.

## Deployment prototype: export a remeasurement queue

After running Milestone 3, score a batch with the saved validation-selected classifier:

```sh
uv run --locked python -m latentra.review \
  --input batch.csv --output recheck.csv --budget 0.10
```

The input is a comma-separated UTF-8 CSV with a unique, non-blank `id` and finite
numeric values for `f_00` through `f_28` except `f_09`. Extra columns, including
`f_09`, are ignored when scoring. The output contains only selected rows, in
priority order, with `id`, `rank` and `risk_score`. The budget is a fraction
between 0 and 1 (default 0.10); a batch of *n* rows has
`floor(n × budget)` rechecks. Ties use the same seeded ordering as the evaluation.
Integer IDs sort numerically; other IDs are kept as text, including padded IDs.

The command does not train a model or use Kaggle credentials. It uses
`artifacts/milestone-3/selection.json` and `selected_model.joblib`; regenerate
both with Milestone 3 if they are missing. On the held-out batch without `f_09`,
the command reproduced the evaluation's queue of 1,960 rows in the same order.
