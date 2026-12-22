# Strategy notes: CMI - Detect Behavior with Sensor Data

Plan, decisions, and what worked / did not. Aggregate numbers only: no subject or sequence ids.

## The task in short

- One label per sequence: which of 18 gestures (8 BFRB-like "Target", 10 "Non-Target").
  A sequence is: move hand to target -> hand at target location -> perform gesture.
  Per row, `phase` is `Transition` or `Gesture`; `behavior` is the finer label (4 values).
  Both exist only in train.csv: usable for training, never as features.
- Sensors: IMU (acc, rot), 5 thermopiles (`thm_*`), 5 time-of-flight sensors with 64 pixels each
  (`tof_*_v*`, -1 = no response). Some sequences have sensor dropouts.
- Hidden test: about 3,500 sequences; half have thermopile/ToF columns present but all null.
  In train.csv only 1.2% of sequences (96 / 8,151) have thermopile and ToF all null, so the
  IMU-only setting must be produced by dropping those columns, not found in the data.
- Metric: mean of binary F1 (Target vs Non-Target) and macro F1 over gestures with all
  Non-Target gestures collapsed into one class.
- Submission: offline Kaggle notebook using the evaluation API (one sequence at a time), 9 hours.

## Decisions

- Folds grouped by subject, stratified by gesture.
- Heavy steps (preprocess, train) run as a private Kaggle CPU notebook (`cmi kaggle push`).
  Kaggle's own scikit-learn (1.6.1 on Python 3.13, vs 1.9.1 locally) gives different folds for
  the same seed, so the job installs the local library versions from a private dataset of PyPI
  wheels and stops if the folds hash or any version differs.
- Two models: IMU-only and all-sensor; route by whether thermopile/ToF data are present.
  Track `cv_imu`, `cv_full` and `cv_mixed` (the leaderboard setting).

## Status

- [x] Scaffold: config, CLI, metric, CV split, baseline with IMU/full routing, synthetic tests
- [x] Download data; confirm column names and phase labels against `configs/base.yaml`
  (8,151 sequences, 81 subjects, 18 gestures; column names match; phase labels are train-only)
- [x] `cmi split`; fold sizes (sequences): 1627 / 1632 / 1631 / 1626 / 1635
- [x] exp000 end to end (Kaggle CPU, ~13 min): cv_imu 0.6696, cv_full 0.7556, cv_mixed 0.7126
- [ ] First late submission to confirm the evaluation API wrapper
- [ ] Read the top public solutions and pick a main approach

## Ideas backlog

- Sequence models (1D CNN / GRU) on the gesture phase; IMU-only branch + optional extra-sensor branch
- Gravity removal and world-frame acceleration from the orientation quaternion
- Handedness and demographics (`train_demographics.csv`) as features
- Train the IMU model with extra-sensor dropout instead of a separate model
