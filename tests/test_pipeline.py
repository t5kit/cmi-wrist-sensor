"""End to end on synthetic data: split -> preprocess -> train -> predict."""

import json

import numpy as np
import pandas as pd

from cmi_wrist_sensor.cli import main
from cmi_wrist_sensor.predict import Predictor


def test_end_to_end(fake_env):
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", "exp000"]) == 0
    assert main(["train", "--exp", "exp000"]) == 0

    record = json.loads((fake_env / "experiments" / "results.jsonl").read_text().splitlines()[-1])
    scores = record["config"]["scores"]
    assert set(scores) == {"cv_imu", "cv_full", "cv_mixed"}
    assert scores["cv_mixed"] > 0.8  # gestures are separable in the synthetic data

    assert main(["predict", "--exp", "exp000"]) == 0
    pred = pd.read_csv(fake_env / "outputs" / "exp000_stats_hgb" / "predictions.csv")
    assert len(pred) == 6
    assert main(["results"]) == 0


def test_imu_only_sequences_use_the_imu_model(fake_env):
    main(["split"])
    main(["preprocess", "--exp", "exp000"])
    main(["train", "--exp", "exp000", "--no-log"])
    from cmi_wrist_sensor.config import load_config

    cfg = load_config("exp000")
    predictor = Predictor(cfg.experiment_dir / "model.joblib", cfg.raw)
    test = pd.read_csv(fake_env / "raw" / "test.csv")
    seq = test[test["sequence_id"] == test["sequence_id"].iloc[0]].copy()
    extra = [c for c in seq.columns if c.startswith(("thm_", "tof_"))]
    seq[extra] = np.nan  # simulate the IMU-only half of the hidden test set
    assert isinstance(predictor.predict_one(seq), str)
    seq_imu = seq.drop(columns=extra)  # columns may also be absent entirely
    assert isinstance(predictor.predict_one(seq_imu), str)


def test_split_is_frozen(fake_env, capsys):
    assert main(["split"]) == 0
    assert main(["split"]) == 0
    assert "frozen" in capsys.readouterr().out
