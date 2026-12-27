# cmi-wrist-sensor

Gesture classification from a wrist-worn multi-sensor device (IMU + thermopiles + time-of-flight),
built for the Kaggle competition
[CMI - Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data):
tell body-focused repetitive behaviors (BFRBs) such as hair pulling or skin picking apart from
everyday gestures such as adjusting glasses, and identify which BFRB it is.

The pipeline is written to be reusable for wearable time-series classification in general:

- variable-length multichannel sequences in, one label per sequence out
- **robust to missing sensors**: a separate IMU-only model is used automatically whenever the
  extra sensors are absent (half of the competition's hidden test set is IMU-only)
- one command per step, every experiment a YAML file, every run logged

> This repository was created in connection with participation in the Kaggle competition
> "CMI 2025 Detect Behavior with Sensor Data Challenge". It is not affiliated with or endorsed by
> the Child Mind Institute or Kaggle.

## Data

**No competition data is included, and none may be committed.** The data comes from de-identified
research participants and is licensed CC BY-NC-SA 4.0 for competition use; the rules prohibit
copying, redistributing or attempting to re-identify it. For the same reason this repository does
not publish trained models, per-subject results or plots of individual recordings.

To get the data, join the competition on Kaggle, accept its rules, set up the Kaggle API
(`~/.kaggle/kaggle.json`) and run `cmi download`. Files go to `data/raw/` by default.

If you use the dataset, cite it as: "CMI 2025 Detect Behavior with Sensor Data Challenge".

## Setup

```bash
uv sync                  # or: pip install -e .
uv run pytest            # runs end to end on synthetic data; no real data needed
```

## Usage

```bash
uv run cmi download
uv run cmi split                      # build and freeze CV folds (once)
uv run cmi preprocess --exp exp000    # per-sequence features, IMU-only and all-sensor views
uv run cmi train --exp exp000         # CV for both views + final models; appends to experiments/results.jsonl
uv run cmi predict --exp exp000       # test.csv -> outputs/<exp>/predictions.csv
uv run cmi results
```

Heavy steps can run on Kaggle instead (a private CPU notebook without internet; the package is
embedded in the job script, and the folds are rebuilt there and checked against the local
`folds.csv` by hash, so neither the data nor the folds leave Kaggle or this machine). The job
uses the same library versions as this machine, so folds and models match a local run:

```bash
uv run cmi kaggle deps   --exp exp000   # once (and after upgrading libraries): pinned wheels
                                        # from PyPI -> private Kaggle dataset
uv run cmi kaggle push   --exp exp000   # build kaggle_jobs/<exp>/ and run it on Kaggle
uv run cmi kaggle status --exp exp000
uv run cmi kaggle fetch  --exp exp000   # model -> outputs/<exp>/, CV result -> results.jsonl
```

GPU experiments (those that set `kaggle.accelerator`) also need `push --gpu`.

To submit (a code competition, so the submission is a notebook): the submission notebook reads
the model from the training job's output on Kaggle (nothing is uploaded again), and a normal run
answers the evaluation API on the public test sequences first, so a broken notebook shows up
before it is submitted:

```bash
uv run cmi kaggle sub-push   --exp exp013   # build kaggle_jobs/<exp>_sub/ and run it once
uv run cmi kaggle sub-status --exp exp013
uv run cmi kaggle submit     --exp exp013   # submit that notebook version
```

An ensemble experiment (see `configs/exp/exp021_ensemble_seeds.yaml`) lists trained experiments
under `ensemble.members` and trains nothing itself. `cmi predict` and the submission notebook
average the class probabilities of all the members' fold models. The members must share
features, columns and preprocessing.

`--exp` and `--paths` accept short names (`exp000`, `kaggle`) or file paths.
Paths can also be set with `CMI_DATA_ROOT`, `CMI_PROCESSED_ROOT`, `CMI_OUTPUT_ROOT`.

## Validation and metric

Folds are grouped by subject (a person is never in both training and validation) and stratified
by gesture. The metric is the competition's: the mean of a binary F1 (BFRB vs. not) and a macro F1
over gestures with all non-BFRB gestures collapsed into one class (`src/cmi_wrist_sensor/evaluation/`).

`cmi train` reports three scores:

| score | meaning |
|---|---|
| `cv_imu` | IMU-only model on every validation sequence |
| `cv_full` | all-sensor model on sequences that have thermopile/ToF data |
| `cv_mixed` | mean of the two: the hidden-test setting (half IMU-only) |

## Layout

```
configs/
  base.yaml            files, column names, metric, CV
  paths/               where it runs (local / kaggle)
  exp/                 one file per experiment
src/cmi_wrist_sensor/
  cli.py               `cmi` command
  data.py              CSV loading, sensor column groups, missing-sensor detection
  features.py          per-sequence features (generic for wrist-worn sensors)
  models/              model registry (`model.type`)
  preprocess.py        train.csv -> feature caches
  train.py             cross-validation and final fits
  predict.py           Predictor (one sequence -> one gesture) for the Kaggle evaluation API
  evaluation/          metric and CV split (frozen)
experiments/
  results.jsonl        one line per run
  strategy.md          plan, decisions, what worked and what did not
notebooks/README.md    how the offline Kaggle submission notebook is built
tests/                 synthetic data + end-to-end tests
```

## Baseline

`exp000_stats_hgb`: summary statistics (mean / std / min / max / first / last) of every channel over
the whole sequence, with ToF pixels reduced to per-sensor mean and minimum distance, and a
histogram gradient boosting classifier per view. The phase labels (`behavior`, `phase`) exist only
in train.csv, so no feature may depend on them (`columns.train_only` in `configs/base.yaml`).
It is a pipeline check, not a competitive model.

## License

Code: [LGPL-2.1](LICENSE), the license the competition specifies for winning solutions.
The competition data is not covered by this license.
