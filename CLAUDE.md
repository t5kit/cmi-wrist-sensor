# CLAUDE.md

Gesture classification from a wrist-worn multi-sensor device, built for the Kaggle competition
"CMI - Detect Behavior with Sensor Data" (finished). Goal: publish a reproducible, reusable
pipeline as open source. This repository is public: everything committed must be safe to show to
the world, in English.

## Rules (always)

1. **Do not change `src/cmi_wrist_sensor/evaluation/`.** The metric and the CV split are the
   yardstick for every score. If you think a change is needed, propose it with a reason instead.
2. **Do not rebuild `folds.csv`** (never run `cmi split --force`).
3. **This is data from de-identified research participants. Treat it accordingly.**
   - Never commit or send out the data or anything derived from it (CSVs, feature caches, OOF
     predictions, trained models, plots of recordings).
   - Never print, log, commit or paste subject ids, sequence ids, raw sensor values or
     per-subject results. Report only aggregate scores, counts and column names.
   - Never try to re-identify anyone or link the data to other sources (prohibited by the rules).
4. **Never commit secrets or personal details** (`kaggle.json`, API keys, tokens, account names,
   local absolute paths).
5. **Ask before using GPU time or submitting to Kaggle** (free GPU quota is limited).
6. If CV suddenly jumps, suspect a leak: log it with `status="suspicious"` and report it.
7. The submission must handle sequences where thermopile/ToF columns are missing or all null.

## Layout

- `src/cmi_wrist_sensor/`: the package
  - `cli.py` (`cmi` command), `config.py` (layered config loading), `data.py` (columns, loading)
  - `features.py`: per-sequence features; keep them device-generic
  - `models/`: models selected by `model.type`; register new ones in `MODELS`
  - `preprocess.py`, `train.py` (CV, both views), `predict.py` (`Predictor`), `tracking.py`
  - `evaluation/`: FROZEN (metric, CV split)
- `configs/`: `base.yaml`, `paths/`, `exp/`
- `experiments/`: `results.jsonl` (run log), `strategy.md` (plan and decisions)
- `data/`: data location (ignored by git)

## How to run experiments

- Add `configs/exp/expNNN_<short_description>.yaml` and run `cmi train --exp expNNN`
- Change one thing per experiment. Commit per experiment and record what worked in strategy.md
- Always look at `cv_imu`, `cv_full` and `cv_mixed`; the leaderboard corresponds to `cv_mixed`
- Never hard-code data paths; use `configs/paths/*.yaml` or `CMI_*` environment variables

## Common commands

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
uv run cmi download
uv run cmi split                 # once, by a human
uv run cmi preprocess --exp exp000
uv run cmi train --exp exp000
uv run cmi predict --exp exp000
uv run cmi results
uv run cmi kaggle push --exp exp000    # heavy steps on Kaggle (CPU); then status / fetch
```
