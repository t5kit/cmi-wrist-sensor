"""Inference.

`Predictor` is what the Kaggle evaluation API calls: one sequence in, one gesture out.
It routes each sequence to the IMU-only model when its thermopile/ToF data are all missing.
`run_predict` applies the same predictor to a CSV (e.g. test.csv) for local checks.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from cmi_wrist_sensor.data import has_extra_sensors
from cmi_wrist_sensor.features import sequence_features


class Predictor:
    def __init__(self, model_path: str | Path, cfg_raw: dict) -> None:
        bundle = joblib.load(model_path)
        self.models = bundle["models"]
        self.features_cfg = bundle["features"]
        self.c = bundle["columns"]
        self.cfg_raw = cfg_raw

    def _columns(self, columns: list[str]):
        from cmi_wrist_sensor.config import Config
        from cmi_wrist_sensor.data import sensor_columns

        return sensor_columns(columns, Config({**self.cfg_raw, "columns": self.c}))

    def predict_one(self, seq: pd.DataFrame) -> str:
        if self.c["order"] in seq.columns:
            seq = seq.sort_values(self.c["order"], kind="stable")
        cols = self._columns(list(seq.columns))
        view = "full" if has_extra_sensors(seq, cols) else "imu"
        feats = sequence_features(
            seq,
            cols,
            self.features_cfg,
            use_extra=(view == "full"),
            phase_column=self.c.get("phase"),
            tof_no_response=self.c["tof_no_response"],
            phase_value=self.c.get("phase_gesture_value", "Gesture"),
        )
        model = self.models[view]
        X = pd.DataFrame([feats]).reindex(columns=model.feature_names_in_)
        return str(model.predict(X)[0])

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        sid = self.c["sequence_id"]
        rows = [
            {"sequence_id": k, "gesture": self.predict_one(g)}
            for k, g in df.groupby(sid, sort=True)
        ]
        return pd.DataFrame(rows, columns=["sequence_id", "gesture"])


def run_predict(
    cfg,
    *,
    input_csv: Path | None = None,
    output: Path | None = None,
    model_path: Path | None = None,
) -> Path:
    predictor = Predictor(model_path or cfg.experiment_dir / "model.joblib", cfg.raw)
    df = pd.read_csv(input_csv or cfg.data_path("test_csv"))
    out = predictor.predict_frame(df)
    output = Path(output or cfg.experiment_dir / "predictions.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"[predict] {len(out)} sequences -> {output}")
    return output
