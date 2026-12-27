"""Cross-validation for both views (IMU only / all sensors), then final fits on all data.

Reported scores (all with the competition metric):
  cv_imu   IMU-only model on every validation sequence
  cv_full  all-sensor model on validation sequences that have thermopile/ToF data
  cv_mixed the hidden-test setting: half IMU-only, half full (the mean of the two)
Only aggregate scores are printed and logged; nothing per subject.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from cmi_wrist_sensor.config import Config
from cmi_wrist_sensor.data import load_train, sensor_columns, sequence_table, target_gestures
from cmi_wrist_sensor.evaluation import cmi_f1
from cmi_wrist_sensor.models import build_model, is_sequence_model
from cmi_wrist_sensor.preprocess import cache_path, load_table
from cmi_wrist_sensor.tracking import log_result


def load_folds(cfg: Config) -> pd.Series:
    if not cfg.folds_csv.exists():
        raise FileNotFoundError(f"{cfg.folds_csv} not found; run `cmi split` first")
    folds = pd.read_csv(cfg.folds_csv)
    return folds.set_index(folds["sequence_id"].astype(str))["fold"]


def _cv(X: pd.DataFrame, y: pd.Series, fold: pd.Series, cfg: Config) -> pd.Series:
    oof = pd.Series(index=X.index, dtype=object)
    for k in sorted(fold.unique()):
        tr, va = fold != k, fold == k
        model = build_model(cfg).fit(X[tr], y[tr])
        oof[va] = model.predict(X[va])
    return oof


def run_cv(cfg: Config, *, log: bool = True) -> dict[str, float]:
    if cfg.raw.get("ensemble"):
        raise ValueError("an ensemble experiment trains nothing; train its members instead")
    t0 = time.time()
    df = load_train(cfg)
    seqs = sequence_table(df, cfg).set_index("sequence_id")
    seqs.index = seqs.index.astype(str)
    targets = target_gestures(seqs.reset_index())
    non_target = cfg["metric"]["non_target_label"]
    fold = load_folds(cfg).reindex(seqs.index)
    if fold.isna().any():
        raise ValueError("folds.csv does not cover every sequence; was it built from this data?")
    y = seqs["gesture"]

    cols = sensor_columns(list(df.columns), cfg)
    has_extra = (
        df.groupby(cfg["columns"]["sequence_id"])[cols.extra].apply(
            lambda g: bool(g.notna().to_numpy().any())
        )
        if cols.extra
        else pd.Series(False, index=seqs.index)
    )
    has_extra.index = has_extra.index.astype(str)
    has_extra = has_extra.reindex(seqs.index).fillna(False).astype(bool)

    scores, models = {}, {}
    sequence_model = is_sequence_model(cfg)
    for view in ("imu", "full"):
        if sequence_model:
            from cmi_wrist_sensor.models import seq_nn
            from cmi_wrist_sensor.sequences import load_windows

            w = load_windows(cache_path(cfg, view))
            order = pd.Index(w.ids).get_indexer(seqs.index)
            if (order < 0).any():
                raise ValueError("window cache does not cover every sequence; rerun preprocess")
            w = w.take(order)
            # model.seed changes only the training randomness (init, batches, augmentation);
            # the folds stay those of folds.csv. It falls back to cv.seed, as before.
            seed = cfg["model"].get("seed", cfg.get("cv", {}).get("seed", 0))
            oof, models[view] = seq_nn.cross_validate(w, y, fold, cfg["model"], seed)
        else:
            X = load_table(cache_path(cfg, view)).reindex(seqs.index)
            oof = _cv(X, y, fold, cfg)
        mask = has_extra if view == "full" else pd.Series(True, index=seqs.index)
        if mask.any():
            scores[f"cv_{view}"] = cmi_f1(y[mask].tolist(), oof[mask].tolist(), targets, non_target)
        if not sequence_model:
            models[view] = build_model(cfg).fit(X, y)
        print(
            f"[train] {view}: CV {scores.get(f'cv_{view}', float('nan')):.4f} "
            f"({int(mask.sum())} sequences)"
        )
    if "cv_full" in scores:
        scores["cv_mixed"] = float(np.mean([scores["cv_imu"], scores["cv_full"]]))
        print(f"[train] mixed (half IMU-only, half full): {scores['cv_mixed']:.4f}")

    out_dir = cfg.experiment_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": models,
            "target_gestures": targets,
            "features": cfg["features"],
            "columns": cfg["columns"],
            "preprocess": cfg.get("preprocess") or {},
            "device": cfg.get("device") or {},
        },
        out_dir / "model.joblib",
    )
    print(f"[train] models -> {out_dir / 'model.joblib'}")

    if log:
        log_result(
            experiment=cfg.experiment_name,
            cv_score=scores.get("cv_mixed", scores.get("cv_imu")),
            config={"features": cfg.get("features"), "model": cfg.get("model"), "scores": scores},
            runtime_sec=round(time.time() - t0, 1),
        )
    return scores
