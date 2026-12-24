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


def _batch(b=6, t=20, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    lengths = [t, t - 5, 8, 3, t, 12][:b]
    mask = torch.zeros(b, t, dtype=torch.bool)
    for i, n in enumerate(lengths):
        mask[i, t - n :] = True
    x = torch.randn(b, t, c, generator=g).masked_fill(~mask[:, :, None], 0.0)
    phase = torch.where(mask, (torch.arange(t) >= t - 4).long().expand(b, t), -1)
    y = torch.tensor([0, 0, 1, 1, 2, 0])[:b]
    return x, mask, phase, y


def test_augment_off_is_identity():
    from cmi_wrist_sensor.models.seq_nn import DEFAULTS, augment

    x, mask, phase, y = _batch()
    ax, am, ap = augment(x, mask, phase, y, dict(DEFAULTS))
    assert torch.equal(ax, x) and torch.equal(am, mask) and torch.equal(ap, phase)


def test_augment_keeps_padding_empty_and_the_end_real():
    from cmi_wrist_sensor.models.seq_nn import DEFAULTS, augment

    torch.manual_seed(0)
    params = {**DEFAULTS, "aug_stretch_prob": 1.0, "aug_scale_prob": 1.0}
    params.update(aug_noise_prob=1.0, aug_mixup_prob=1.0)
    x, mask, phase, y = _batch()
    for _ in range(20):
        ax, am, ap = augment(x, mask, phase, y, params)
        assert ax.shape == x.shape and torch.isfinite(ax).all()
        assert (ax[~am] == 0).all() and (ap[~am] == -1).all()
        assert am[:, -1].all()  # the gesture end stays in the window
        assert set(ap[am].unique().tolist()) <= {0, 1}


def test_stretch_by_one_is_identity():
    from cmi_wrist_sensor.models.seq_nn import DEFAULTS, augment

    x, mask, phase, y = _batch()
    params = {**DEFAULTS, "aug_stretch_prob": 1.0, "aug_stretch": 0.0}
    ax, am, ap = augment(x, mask, phase, y, params)
    torch.testing.assert_close(ax, x)
    assert torch.equal(am, mask) and torch.equal(ap, phase)


def test_sequence_model_trains_with_augmentation(fake_env):
    cfg = yaml.safe_load(resolve_config("exp013", "exp").read_text())
    cfg["experiment"]["name"] = "exp013_tiny"
    cfg["features"]["window"] = 48
    cfg["model"]["params"].update(hidden=16, cnn_channels=8, epochs=3, batch_size=16, lr=0.01)
    path = fake_env / "exp013_tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", str(path)]) == 0
    assert main(["train", "--exp", str(path), "--no-log"]) == 0
    assert main(["predict", "--exp", str(path)]) == 0


def test_drop_sensors_blanks_whole_samples():
    from cmi_wrist_sensor.models.seq_nn import drop_sensors

    torch.manual_seed(0)
    x = torch.ones(200, 10, 3)
    out = drop_sensors(x, 0.3)
    per_sample = out.sum(dim=(1, 2))
    assert set(per_sample.unique().tolist()) <= {0.0, 30.0}
    assert 0.15 < (per_sample == 0).float().mean() < 0.45
    assert torch.equal(drop_sensors(x, 0.0), x)


def test_sequence_model_trains_with_weight_ema(fake_env):
    cfg = yaml.safe_load(resolve_config("exp014", "exp").read_text())
    assert cfg["model"]["params"]["ema"] > 0
    cfg["experiment"]["name"] = "exp014_tiny"
    cfg["features"]["window"] = 48
    cfg["model"]["params"].update(hidden=16, cnn_channels=8, epochs=3, batch_size=16, ema=0.9)
    path = fake_env / "exp014_tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", str(path)]) == 0
    assert main(["train", "--exp", str(path), "--no-log"]) == 0
    assert main(["predict", "--exp", str(path)]) == 0
