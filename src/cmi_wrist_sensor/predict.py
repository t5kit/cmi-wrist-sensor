"""Inference.

`Predictor` is what the Kaggle evaluation API calls: one sequence (and its subject's
demographics) in, one gesture out.
It routes each sequence to the IMU-only model when its thermopile/ToF data are all missing.
`run_predict` applies the same predictor to a CSV (e.g. test.csv) for local checks.

An ensemble experiment (`ensemble.members` in its config) trains nothing itself: it averages the
class probabilities of its members' sequence models, whose fold models are pooled into one bundle.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from cmi_wrist_sensor.data import has_extra_sensors
from cmi_wrist_sensor.features import sequence_features

# What every member of an ensemble must share for their probabilities to be averaged.
SHARED = ("features", "columns", "preprocess", "device")


def ensemble_members(cfg) -> list[str]:
    return list((cfg.raw.get("ensemble") or {}).get("members") or [])


def model_paths(cfg) -> list[Path]:
    """The model file(s) an experiment predicts with: its own, or its ensemble members'."""
    members = ensemble_members(cfg)
    if members:
        return [cfg.output_root / name / "model.joblib" for name in members]
    return [cfg.experiment_dir / "model.joblib"]


def merge_bundles(bundles: list[dict]) -> dict:
    """Pool the fold models of several trained sequence-model bundles (equal weight per fold)."""
    first = bundles[0]
    for b in bundles[1:]:
        for key in SHARED:
            if b.get(key) != first.get(key):
                raise ValueError(f"ensemble members differ in {key!r}; they cannot be averaged")
    models = {}
    for view, model in first["models"].items():
        parts = [b["models"][view] for b in bundles]
        if not all(isinstance(m, dict) and m.get("kind") == "sequence" for m in parts):
            raise ValueError("only sequence models can be ensembled")
        for m in parts[1:]:
            if list(m["classes"]) != list(model["classes"]) or m["names"] != model["names"]:
                raise ValueError(f"ensemble members differ in classes or channels ({view})")
        models[view] = {**model, "folds": [s for m in parts for s in m["folds"]]}
    return {**first, "models": models}


class Predictor:
    def __init__(self, model_path: str | Path | list[str | Path], cfg_raw: dict) -> None:
        paths = model_path if isinstance(model_path, list) else [model_path]
        bundles = [joblib.load(p) for p in paths]
        bundle = bundles[0] if len(bundles) == 1 else merge_bundles(bundles)
        self.models = bundle["models"]
        self.features_cfg = bundle["features"]
        self.c = bundle["columns"]
        self.preprocess = bundle.get("preprocess") or {}
        self.device = bundle.get("device") or {}
        self.cfg_raw = cfg_raw

    def _columns(self, columns: list[str]):
        from cmi_wrist_sensor.config import Config
        from cmi_wrist_sensor.data import sensor_columns

        return sensor_columns(columns, Config({**self.cfg_raw, "columns": self.c}))

    def predict_one(self, seq: pd.DataFrame, demographics: pd.DataFrame | None = None) -> str:
        if self.preprocess.get("mirror_left_handed"):
            if demographics is None:
                raise ValueError("this model mirrors left-handed recordings: pass demographics")
            from cmi_wrist_sensor.config import Config
            from cmi_wrist_sensor.handedness import mirror_left_handed

            cfg = Config({**self.cfg_raw, "columns": self.c, "device": self.device})
            seq = mirror_left_handed(seq, demographics, cfg)
        if self.c["order"] in seq.columns:
            seq = seq.sort_values(self.c["order"], kind="stable")
        cols = self._columns(list(seq.columns))
        view = "full" if has_extra_sensors(seq, cols) else "imu"
        model = self.models[view]
        if isinstance(model, dict) and model.get("kind") == "sequence":
            return self._predict_sequence(seq, cols, view, model)
        feats = sequence_features(
            seq,
            cols,
            self.features_cfg,
            use_extra=(view == "full"),
            phase_column=self.c.get("phase"),
            tof_no_response=self.c["tof_no_response"],
            phase_value=self.c.get("phase_gesture_value", "Gesture"),
            device=self.device,
        )
        X = pd.DataFrame([feats]).reindex(columns=model.feature_names_in_)
        return str(model.predict(X)[0])

    def _predict_sequence(self, seq: pd.DataFrame, cols, view: str, model: dict) -> str:
        import numpy as np

        from cmi_wrist_sensor.models.seq_nn import ensemble_predict
        from cmi_wrist_sensor.sequences import Windows, sequence_channels, to_window

        values, names = sequence_channels(
            seq,
            cols,
            self.features_cfg,
            use_extra=(view == "full"),
            device=self.device,
            tof_no_response=self.c["tof_no_response"],
        )
        x, mask = to_window(values, int(self.features_cfg["window"]))
        expected = model["names"]
        if names != expected:  # e.g. a sensor column absent entirely: align by name
            pos = {n: i for i, n in enumerate(names)}
            aligned = np.full((x.shape[0], len(expected)), np.nan, dtype=np.float32)
            for j, n in enumerate(expected):
                if n in pos:
                    aligned[:, j] = x[:, pos[n]]
            x = np.where(mask[:, None], aligned, 0.0).astype(np.float32)
        w = Windows(ids=np.array(["_"]), x=x[None], mask=mask[None], names=expected)
        return str(ensemble_predict(model, w)[0])

    def predict_frame(
        self, df: pd.DataFrame, demographics: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        sid = self.c["sequence_id"]
        rows = [
            {"sequence_id": k, "gesture": self.predict_one(g, demographics)}
            for k, g in df.groupby(sid, sort=True)
        ]
        return pd.DataFrame(rows, columns=["sequence_id", "gesture"])


def run_predict(
    cfg,
    *,
    input_csv: Path | None = None,
    demographics_csv: Path | None = None,
    output: Path | None = None,
    model_path: Path | None = None,
) -> Path:
    predictor = Predictor([model_path] if model_path else model_paths(cfg), cfg.raw)
    df = pd.read_csv(input_csv or cfg.data_path("test_csv"))
    demo_path = demographics_csv or cfg.data_path("test_demographics_csv")
    demographics = pd.read_csv(demo_path) if demo_path.exists() else None
    out = predictor.predict_frame(df, demographics)
    output = Path(output or cfg.experiment_dir / "predictions.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"[predict] {len(out)} sequences -> {output}")
    return output
