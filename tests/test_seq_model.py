"""Sequence model end to end on synthetic data (tiny network, few epochs, CPU)."""

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from cmi_wrist_sensor.cli import main  # noqa: E402
from cmi_wrist_sensor.config import load_config, resolve_config  # noqa: E402
from cmi_wrist_sensor.predict import Predictor  # noqa: E402
from cmi_wrist_sensor.sequences import to_window  # noqa: E402


def test_to_window_keeps_the_end_and_pads_the_start():
    v = np.arange(10, dtype=np.float32).reshape(5, 2)
    x, m = to_window(v, 3)
    np.testing.assert_array_equal(x, v[2:])
    assert m.all()
    x, m = to_window(v, 7)
    np.testing.assert_array_equal(x[2:], v)
    assert (x[:2] == 0).all() and m.tolist() == [False, False] + [True] * 5


@pytest.fixture
def tiny_exp(fake_env):
    cfg = yaml.safe_load(resolve_config("exp010", "exp").read_text())
    cfg["experiment"]["name"] = "exp010_tiny"
    cfg["features"]["window"] = 48
    cfg["model"]["params"].update(hidden=16, cnn_channels=8, epochs=12, batch_size=16, lr=0.01)
    path = fake_env / "exp010_tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_sequence_model_end_to_end(tiny_exp, fake_env):
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", tiny_exp]) == 0
    assert main(["train", "--exp", tiny_exp, "--no-log"]) == 0
    assert main(["predict", "--exp", tiny_exp]) == 0
    pred = pd.read_csv(fake_env / "outputs" / "exp010_tiny" / "predictions.csv")
    assert len(pred) == 6

    cfg = load_config(tiny_exp)
    predictor = Predictor(cfg.experiment_dir / "model.joblib", cfg.raw)
    test = pd.read_csv(fake_env / "raw" / "test.csv")
    demo = pd.read_csv(fake_env / "raw" / "test_demographics.csv")
    seq = test[test["sequence_id"] == test["sequence_id"].iloc[0]].copy()
    extra = [c for c in seq.columns if c.startswith(("thm_", "tof_"))]
    seq[extra] = np.nan  # IMU-only, as in half of the hidden test set
    assert isinstance(predictor.predict_one(seq, demo), str)
    assert isinstance(predictor.predict_one(seq.drop(columns=extra), demo), str)
    short = seq.drop(columns=extra).iloc[:5]  # shorter than the window
    assert isinstance(predictor.predict_one(short, demo), str)
