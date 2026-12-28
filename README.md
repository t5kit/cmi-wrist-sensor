# cmi-wrist-sensor

![cmi-wrist-sensor: gesture classification from a wrist-worn multi-sensor device](docs/images/banner.svg)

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

![Pipeline: preprocess, cross-validate, then route each test sequence to the IMU-only or the all-sensor model](docs/images/pipeline.svg)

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
uv run cmi kaggle sub-push   --exp exp021   # build kaggle_jobs/<exp>_sub/ and run it once
uv run cmi kaggle sub-status --exp exp021
uv run cmi kaggle submit     --exp exp021   # submit that notebook version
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

## Model

The main model (`seq_cnn_gru`, `src/cmi_wrist_sensor/models/seq_nn.py`) reads the last 128
samples of a sequence. IMU channels and, in the all-sensor view, thermopile and ToF channels go
through their own residual CNN branches; ToF pixels are first read as 8x8 frames by a small
shared 2D CNN. A bidirectional GRU and attention pooling over the real (unpadded) samples feed
the gesture head. Two auxiliary heads learn from labels that exist only in train.csv (the
per-sample phase and the body orientation); they shape training and are not needed at
prediction time.

![Sequence model: IMU and thermopile/ToF CNN branches, BiGRU, attention pooling, three heads](docs/images/model.svg)

Augmentation happens on training batches only, so predictions always see the plain window.
Random crops did the most for the IMU-only view (see Results).

![Schematic of the training-time augmentations: crop, stretch, scale and noise, mixup, sensor dropout](docs/images/augmentation.svg)

## Layout

```
configs/
  base.yaml            files, column names, metric, CV
  paths/               where it runs (local / kaggle)
  exp/                 one file per experiment
src/cmi_wrist_sensor/
  cli.py               `cmi` command
  data.py              CSV loading, sensor column groups, missing-sensor detection
  features.py          per-sequence features and channels (generic for wrist-worn sensors)
  imu.py               orientation maths: tilt, gravity-free acceleration, angular velocity
  handedness.py        mirror left-handed recordings into the right-handed frame
  sequences.py         fixed-length windows for the sequence model
  models/              model registry (`model.type`); seq_nn.py is the sequence model
  preprocess.py        train.csv -> feature / window caches
  train.py             cross-validation and final fits
  predict.py           Predictor (one sequence -> one gesture) for the Kaggle evaluation API,
                       seed ensembles
  kaggle_job.py        training jobs on Kaggle (`cmi kaggle push / status / fetch`)
  kaggle_submit.py     submission notebook (`cmi kaggle sub-push / submit`)
  tracking.py          experiments/results.jsonl
  evaluation/          metric and CV split (frozen)
experiments/
  results.jsonl        one line per run
  strategy.md          plan, decisions, what worked and what did not
notebooks/README.md    how the offline Kaggle submission notebook is built
docs/make_figures.py   draws the figures in docs/images/ (diagrams and aggregate scores only)
tests/                 synthetic data + end-to-end tests
```

## Results

All scores use the frozen 5-fold, subject-grouped CV above; LB scores are late submissions
(the competition had ended). The table lists milestones; every run in between is in
`experiments/results.jsonl`, its config in `configs/exp/`, and the reasoning in
`experiments/strategy.md`.

![Line chart of cv_imu, cv_full, cv_mixed and private LB by milestone](docs/images/scores.svg)

| experiment | change | cv_imu | cv_full | cv_mixed | public LB | private LB |
|---|---|---|---|---|---|---|
| exp000 | baseline: per-channel summary statistics + gradient boosting | 0.670 | 0.756 | 0.713 | | |
| exp002 | + left-handed mirror, gravity-free acceleration, angular velocity | 0.703 | 0.770 | 0.737 | | |
| exp010 | sequence model (CNN + BiGRU + attention) on the last 128 samples | 0.770 | 0.824 | 0.797 | | |
| exp013 | + augmentation, 80 epochs, sensor dropout | 0.781 | 0.844 | 0.813 | 0.8389 | 0.8249 |
| exp016 | + ToF as 8x8 frames (small 2D CNN), mirror within the frames | 0.782 | 0.857 | 0.819 | 0.8445 | 0.8250 |
| exp017 | tilt (world up in device frame) instead of the raw quaternion | 0.785 | 0.857 | 0.821 | | |
| exp018 | + random crops of the recording during training | 0.795 | 0.858 | 0.827 | 0.8487 | 0.8393 |
| exp019 | shortest crop 30% (the base for what follows) | 0.797 | 0.858 | 0.827 | | |
| **exp021** | **mean of exp019 and the same model with another seed** | | | | **0.8519** | **0.8425** |

What did not help (within run-to-run noise): weight EMA (exp014), four seeds instead of two
(exp024), random rotations of the device frame (exp025). Retraining exp019 with only the seed
changed (exp020, exp022, exp023) moves cv_mixed by about 0.003 and cv_full by about 0.007, so
smaller single-run differences are noise. The ensembles are not scored in CV: out-of-fold
probabilities are not saved.

To reproduce the best submission (after `cmi download` and `cmi split`; training runs on a
Kaggle T4 GPU, about an hour per model):

```bash
uv run cmi kaggle deps --exp exp019
uv run cmi kaggle push --exp exp019 --gpu     # then status / fetch, likewise for exp020
uv run cmi kaggle push --exp exp020 --gpu
uv run cmi kaggle sub-push --exp exp021        # the ensemble reads both training jobs' models
uv run cmi kaggle submit   --exp exp021
```

`exp000_stats_hgb` remains the pipeline check: summary statistics (mean / std / min / max /
first / last) of every channel, ToF pixels reduced to per-sensor mean and minimum distance, and a
histogram gradient boosting classifier per view. The phase labels (`behavior`, `phase`) exist
only in train.csv, so no input may depend on them (`columns.train_only` in `configs/base.yaml`);
the sequence model uses them only as an auxiliary training target.

## License

Code: [LGPL-2.1](LICENSE), the license the competition specifies for winning solutions.
The competition data is not covered by this license.
