"""End to end on synthetic data: split -> preprocess -> train -> predict."""

import json

import numpy as np
import pandas as pd
import pytest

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


def test_features_do_not_depend_on_train_only_columns(fake_env):
    """Every feature the models were trained on must be computable from test.csv."""
    from cmi_wrist_sensor.config import load_config
    from cmi_wrist_sensor.data import has_extra_sensors
    from cmi_wrist_sensor.features import sequence_features

    main(["split"])
    main(["preprocess", "--exp", "exp000"])
    main(["train", "--exp", "exp000", "--no-log"])
    cfg = load_config("exp000")
    predictor = Predictor(cfg.experiment_dir / "model.joblib", cfg.raw)
    test = pd.read_csv(fake_env / "raw" / "test.csv")
    assert not set(cfg["columns"]["train_only"]) & set(test.columns)
    for _, seq in test.groupby("sequence_id"):
        cols = predictor._columns(list(seq.columns))
        view = "full" if has_extra_sensors(seq, cols) else "imu"
        feats = sequence_features(
            seq,
            cols,
            predictor.features_cfg,
            use_extra=(view == "full"),
            phase_column=predictor.c.get("phase"),
            tof_no_response=predictor.c["tof_no_response"],
        )
        missing = set(predictor.models[view].feature_names_in_) - set(feats)
        assert not missing, f"{view} model features not computable from test data: {missing}"


def test_phase_features_are_refused_when_phase_is_train_only(fake_env):
    from cmi_wrist_sensor.config import load_config
    from cmi_wrist_sensor.preprocess import features_for

    cfg = load_config("exp000")
    cfg.raw["features"]["gesture_phase_stats"] = True
    train = pd.read_csv(fake_env / "raw" / "train.csv")
    with pytest.raises(ValueError, match="gesture_phase_stats"):
        features_for(train, cfg, "imu")
