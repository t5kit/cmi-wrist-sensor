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
- [x] exp001 mirror left-handed (10 of 81 subjects, 12.5% of sequences): cv_imu 0.6727,
  cv_full 0.7582, cv_mixed 0.7155 (+0.003 on all three vs exp000). Small but consistent; kept.
  The effect is limited because only an eighth of the data changes and summary stats are
  partly symmetric already; expect more from it with sequence models.
- [x] exp002 + gravity-free acceleration, angular velocity, jerk: cv_imu 0.7033, cv_full 0.7700,
  cv_mixed 0.7367 (+0.021 vs exp001; IMU-only +0.031). Kept. Kaggle CPU run ~18 min.
- [x] exp010 sequence model (SE-CNN + BiGRU, last 128 samples, aux phase/orientation, no
  augmentation): cv_imu 0.7701, cv_full 0.8238, cv_mixed 0.7970 (+0.060 vs exp002). Kaggle T4.
  Large jump, so checked for leaks: inputs are only acc/rot/thm/tof and channels derived from
  them (no train-only column); normalization is fit per training fold; no epoch is selected on
  validation; folds are subject-grouped and frozen. The gain is in line with the move from
  summary statistics to sequence models in the top solutions (still below their ~0.84 / ~0.90).
- [x] exp011 = exp010 + augmentation (time stretch around the window end, per-channel scaling,
  noise, same-gesture mixup): cv_imu 0.7781, cv_full 0.8287, cv_mixed 0.8034 (+0.006 vs
  exp010). Kaggle T4, training ~12 min. Smaller gain than the top write-ups suggest; candidates
  to try one at a time: longer training (augmented runs usually need more epochs), weight EMA,
  random dropout of the thermopile/ToF branch.
- [x] exp012 = exp011 with 80 epochs instead of 40: cv_imu 0.7805, cv_full 0.8336, cv_mixed
  0.8070 (+0.004 vs exp011). Kaggle T4, training ~24 min. Longer training helps a little but
  doubles the cost; keep 80 epochs as the new base and look elsewhere for larger gains.
- [x] exp013 = exp012 + thermopile/ToF dropout (p=0.3) in the all-sensor view: cv_imu 0.7813,
  cv_full 0.8437, cv_mixed 0.8125 (+0.006 vs exp012). Kaggle T4, training ~24 min. The gain is
  all in the all-sensor view (+0.010), as expected; the IMU-only view is unaffected by the
  change and moved by +0.001 (run-to-run noise). Keep it.
- [x] exp014 = exp013 + weight EMA (decay 0.999): cv_imu 0.7804, cv_full 0.8431, cv_mixed
  0.8117 (-0.001 vs exp013, within run-to-run noise). Kaggle T4, training ~25 min. No gain:
  the cosine schedule already ends at a learning rate near 0, so the last weights are already
  smooth. Drop it; exp013 stays the base.
- [x] exp015 = exp013 + ToF pixels as channels and a shared per-frame 2D CNN over each 8x8
  ToF frame (all-sensor view): cv_imu 0.7807, cv_full 0.8490, cv_mixed 0.8149 (+0.002 vs
  exp013; cv_full +0.005, cv_imu unchanged as expected). Kaggle T4, training ~54 min (2.3x
  exp013). A real but small gain for the cost; keep it as the new best, and fix the in-frame
  mirroring below before judging ToF images further.
- [x] In-frame ToF mirror (CPU analysis on train.csv, gesture phase, aggregates only): for each
  sensor, compared the per-pixel response rate and mean distance of left-handed frames (after
  the 3 <-> 5 swap) with right-handed ones under six flips/rotations, against a noise floor from
  two random right-handed groups of the same size (0.049-0.059). Best per sensor, all at the
  noise floor: tof_1 cols 0.058 (none 0.203), tof_2 cols 0.042 (0.155), tof_3 rows 0.049
  (0.082), tof_4 cols 0.070 (0.244; rot180 0.070), tof_5 rows 0.056 (0.258). Added as
  `device.mirror.flip_frames`; the package's mirror reproduces these gaps. Per-sensor mean/min
  are unchanged, so only pixel-level experiments (exp015+) are affected.
- [x] exp016 = exp015 with the in-frame mirror (exp015 ran before it, at 71432d8): cv_imu
  0.7820, cv_full 0.8566, cv_mixed 0.8193 (+0.004 vs exp015; cv_full +0.008, the IMU-only view
  is unaffected and moved by +0.001, noise). Kaggle T4, training ~54 min. The mirror fix pays
  off; with it, ToF frames add +0.013 cv_full over exp013. New best.
- [x] Late submission of exp016 (submission notebook version 1 at aae9220): public LB 0.8445
  (+0.006 vs exp013), private LB 0.8250 (+0.000). CV gained +0.007 over exp013; the public
  board moved with it, the private board did not. The test sets are small, so a gain of this
  size is within LB noise; keep trusting CV, and expect larger gains from the IMU-only view
  (about half the hidden test set) than from more ToF work.
- [x] exp017 = exp016 with tilt (world up in the device frame) instead of the raw quaternion:
  cv_imu 0.7849, cv_full 0.8574, cv_mixed 0.8212 (+0.002 vs exp016; cv_imu +0.003, cv_full
  +0.001). Kaggle T4, training ~55 min (after ~2.5 h in the GPU queue). Small but in the
  expected direction and the inputs are cleaner; keep it. The heading was not what holds the
  IMU-only view back; look at the window (random crops) next.
- [x] exp018 = exp017 + random crops of the real samples during training (p=0.5, keep 50-100%,
  end up to 10% early): cv_imu 0.7950, cv_full 0.8579, cv_mixed 0.8265 (+0.005 vs exp017;
  cv_imu +0.010, cv_full +0.001). Kaggle T4, training ~60 min (after ~3 h in the GPU queue).
  The gain is mostly on the IMU-only view, which fits the idea: the model leans less on the
  exact start and end of the recording. Not a leak suspect: the change touches training
  inputs only, and the size is in line with earlier augmentation gains. Keep it; new best.
- [x] Late submission of exp018 (submission notebook version 1 at fefc74d): public LB 0.8487
  (+0.004 vs exp016), private LB 0.8393 (+0.014). The first clear gain on the private board,
  and it came with the IMU-only gain in CV, as expected: the IMU-only view is where the
  hidden test set rewards work. Next steps should keep targeting cv_imu.
- [x] exp019 = exp018 with the shortest random crop at 30% of the real samples instead of 50%
  (p=0.5 and the end shift unchanged): cv_imu 0.7969, cv_full 0.8577, cv_mixed 0.8273
  (+0.001 vs exp018; cv_imu +0.002, cv_full -0.000). Kaggle T4, training ~60 min (after
  ~1.8 h in the GPU queue). Same direction as exp018 but small, likely within run-to-run
  noise (not measured yet). Shorter crops do not hurt; keep 0.3. The crop strength looks
  close to saturated, so the next IMU gain should come from elsewhere.
- [x] exp020 = exp019 with training seed 43 (new `model.seed`; falls back to `cv.seed`, so
  earlier runs are unchanged; folds untouched): cv_imu 0.7953, cv_full 0.8575, cv_mixed
  0.8264 (vs exp019: cv_imu -0.002, cv_full -0.000, cv_mixed -0.001). Kaggle T4, training
  ~60 min (after ~2.5 h in the GPU queue). So the seed alone moves cv_mixed by about 0.001
  and cv_imu by about 0.002: exp019 vs exp018 (+0.001) was noise, and only gains clearly
  above ~0.002 should count. The ensemble cannot be scored in CV yet, because out-of-fold
  probabilities are not saved (only labels).
- [x] exp021 = seed ensemble of exp019 + exp020: no training; the predictor pools both
  members' fold models (10 per view) and averages class probabilities. Checked on the
  leaderboard (CPU submission notebook at 9d1d70f, version 1), since CV cannot score it yet:
  public LB 0.8519, private LB 0.8425 (+0.003 on both vs exp018, the best single model
  submitted; exp019 and exp020 alone were not submitted). Small, but both boards agree and
  it costs no training, only CPU time at prediction. Keep ensembling; more seeds are likely
  worth a little more, with diminishing returns.
- [x] exp022 / exp023 = exp019 with training seeds 44 / 45 (members for a 4-seed ensemble,
  exp024). Kaggle T4, pushed together, ~60 min each. exp022: cv_imu 0.7966, cv_full 0.8614,
  cv_mixed 0.8290. exp023: cv_imu 0.7980, cv_full 0.8547, cv_mixed 0.8264. Over the four
  seeds (42-45) the spread (max - min) is cv_imu 0.003, cv_full 0.007, cv_mixed 0.003: the
  seed noise is larger than the two-seed estimate, mostly on the full view. Treat single-run
  differences below ~0.003 in cv_mixed (and ~0.007 in cv_full) as noise.
- [x] exp024 = seed ensemble of exp019, exp020, exp022, exp023 (40 fold models per view).
  Leaderboard check (CPU submission notebook at c9f2492, version 1): public LB 0.8506,
  private LB 0.8407 (vs exp021, two seeds: -0.001 / -0.002). No gain from seeds three and
  four; the difference is within what LB noise allows. Prediction is about 4x slower than
  one model (still far inside the time limit). Stop adding seeds: the remaining error is not
  variance between runs. Either ensemble is fine as the final submission; exp021 holds the
  best LB.
- [x] exp025 = exp019 + random device-frame rotations during training (p=0.5, up to 15
  degrees about a random axis; every acc/tilt/lin_acc/ang_vel/jerk vector of a sample turned
  together, norms unchanged). Targets the IMU-only view: the device sits a little differently
  on each wrist. Compare with the seed spread of exp019/020/022/023 (cv_imu 0.7953-0.7980).
  Result: cv_imu 0.7982, cv_full 0.8566, cv_mixed 0.8274 (seed means: 0.7967 / 0.8578 /
  0.8273). Kaggle T4, ~58 min. Within the seed spread on every view: no measurable effect.
  Not kept (exp019 stays the base). Mounting differences seem small already, or the tilt
  input and the mirror cover them.
- [x] First late submission (exp013, notebook version 2 at 3abac45): public LB 0.8389,
  private LB 0.8249 (CV cv_mixed 0.8125). The submission path works end to end, and LB sits a
  little above CV, so CV is a usable (slightly pessimistic) guide. The submission
  notebook is generated by `cmi kaggle sub-build`; checked locally with the official gateway on
  test.csv as given and with every thermopile/ToF value blanked (both answered all sequences).
- [ ] Read the top public solutions and pick a main approach

## What top solutions did (survey, 2026-12)

Kaggle writeup pages are rendered by JavaScript and could not be read automatically; the points
below come from the 7th-place slide deck [1], search-result summaries of the 1st / 3rd / 8th /
13th writeups [2], and a silver-medal repository [3]. Numbers are as reported by those authors.

- Scale of the gap: reported IMU-only CV around 0.84-0.85 and all-sensor CV around 0.90 (3rd:
  0.844 / 0.897), vs our exp000 0.67 / 0.76.
- Everyone kept two models (IMU-only and all-sensor) and routed or blended by sensor presence.
- Preprocessing that mattered: mirror left-handed recordings to right-handed (flip some IMU axes,
  swap the left/right thermopile and ToF sensors); correct devices worn rotated 180 degrees;
  gravity removal from the quaternion (the 7th place called it the biggest single gain),
  angular velocity, jerk; ToF -1 as missing and per-sensor 8x8 handling.
- Models: sequence neural nets (1D CNN / GRU / LSTM / attention / transformer; 7th place also a
  2D CNN on the channel x time image), not per-sequence statistics.
- Train-only labels as auxiliary targets: per-timestep phase, orientation, the 18 raw gestures.
- Sequence length: the last part of the sequence (where the gesture is), with random crops.
- Augmentation was a large gain on this small dataset: time / magnitude warping, jitter, scaling,
  random sensor dropout, mixup within class. Model EMA for stable validation.
- Ensembles of several architectures; IMU and all-sensor models blended.
- Post-processing on test-time subject grouping (Hungarian assignment or soft balancing of
  gestures across one subject's sequences): about +0.005 private LB for the 7th place, more for
  teams that also modeled orientation and initial state.

Sources: [1] https://speakerdeck.com/rist/cmi-detect-behavior-with-sensor-data
[2] https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/writeups
[3] https://github.com/chenfeng-huang/Kaggle_Silver_Medal_Solutioun_CMI-DBSD

## Proposed roadmap (one change per experiment; not yet agreed)

1. exp001-003, CPU, existing stats model: handedness mirroring; gravity removal + angular
   velocity + jerk; per-sensor ToF / thermopile features. Checks each preprocessing step cheaply.
   Mirroring needs demographics at prediction time: extend `Predictor` to take them.
2. Upside-down devices: detect from the data (gravity direction), never from a list of ids.
3. exp010+: a 1D CNN/GRU sequence model (needs GPU): IMU branch + extra-sensor branch with random
   sensor dropout, last-N-steps crop, auxiliary heads on phase / orientation / 18 gestures,
   augmentation, EMA.
4. Ensembling.
5. Subject-level post-processing: optional and off by default (competition-specific, uses
   subject grouping). Evaluate on CV folds, which are subject-grouped, so it can be simulated.

## IMU-only view: findings and plan (2026-12-26)

cv_imu is the weakest part (0.782 vs ~0.84 reported by top teams) and about half of the hidden
test set is IMU-only. CPU checks on train.csv (aggregates only):

- Raw quaternion channels do not mirror cleanly. After the handedness mirror, a left-vs-right
  AUC on per-sequence means is 0.48-0.54 for acc_x/y/z and for world-up expressed in the device
  frame (g_x/y/z, from the quaternion), but 0.64-0.78 for rot_x/y/z. The quaternion also
  carries the heading around the vertical axis, which has no fixed meaning across recordings
  and which the device-frame mirror cannot map. Gravity direction in the device frame (tilt)
  mirrors cleanly.
- Devices worn rotated 180 degrees: 2 of 81 subjects have the per-subject mean of both g_x and
  g_y (and of acc_x and acc_y) opposite to the population (204 sequences). One sequence alone
  is a weak signal: a both-signs-opposite rule flags 104/204 of those sequences and 911/7897
  of the others. So a per-sequence correction at prediction time is not reliable; a
  subject-level one needs test-time grouping (like post-processing).

Candidates, in order (one change each, Kaggle T4 ~55 min each since both views are trained):
1. Heading-free orientation: feed tilt (world-up in the device frame) instead of the raw
   quaternion channels; keep angular velocity and linear acceleration (already device-frame).
2. Random crop of the window end during training (top-solution augmentation not yet tried).
3. Correct the 2 flipped-device subjects in the training data only (detected from the data at
   subject level, never from an id list).
4. Seed / architecture ensembles; subject-level post-processing (optional, off by default).

## Ideas backlog

- Train the IMU model with extra-sensor dropout instead of a separate model
- Demographics (age, height, arm length) as features
