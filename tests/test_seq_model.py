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

    # a two-member ensemble of the same model pools the folds and predicts the same labels
    model = cfg.experiment_dir / "model.joblib"
    pair = Predictor([model, model], cfg.raw)
    assert len(pair.models["imu"]["folds"]) == 2 * len(predictor.models["imu"]["folds"])
    pd.testing.assert_frame_equal(
        pair.predict_frame(test, demo), predictor.predict_frame(test, demo)
    )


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
    cfg = yaml.safe_load(resolve_config("exp025", "exp").read_text())
    cfg["experiment"]["name"] = "exp025_tiny"
    cfg["features"]["window"] = 48
    cfg["model"]["params"].update(hidden=16, cnn_channels=8, epochs=3, batch_size=16, lr=0.01)
    path = fake_env / "exp025_tiny.yaml"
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


def test_tof_pixel_layout():
    from cmi_wrist_sensor.models.seq_nn import tof_pixel_layout

    names = ["thm_1", "tof_1_mean"] + [f"tof_2_v{k}" for k in reversed(range(64))]
    names += [f"tof_1_v{k}" for k in range(64)] + ["tof_3_v0"]  # tof_3 incomplete: not an image
    layout = tof_pixel_layout(names)
    assert len(layout) == 2
    assert [names[p] for p in layout[0]] == [f"tof_1_v{k}" for k in range(64)]
    assert [names[p] for p in layout[1]] == [f"tof_2_v{k}" for k in range(64)]
    assert tof_pixel_layout(["thm_1", "tof_1_mean"]) == []


def test_tof_frames_network_shapes():
    from cmi_wrist_sensor.models.seq_nn import DEFAULTS, build_network

    extra = ["thm_1"] + [f"tof_{s}_v{k}" for s in (1, 2) for k in range(64)]
    layout = [[1 + k for k in range(64)], [65 + k for k in range(64)]]
    net = build_network(4, len(extra), 5, 2, {**DEFAULTS, "hidden": 8, "cnn_channels": 4}, layout)
    b, t = 3, 16
    mask = torch.ones(b, t, dtype=torch.bool)
    g, ph, ori = net(torch.randn(b, t, 4), torch.randn(b, t, len(extra)), mask)
    assert g.shape == (b, 5) and ph.shape == (b, t) and ori.shape == (b, 2)


def test_sequence_model_trains_with_tof_frames(fake_env):
    cfg = yaml.safe_load(resolve_config("exp017", "exp").read_text())
    cfg["experiment"]["name"] = "exp017_tiny"
    cfg["features"]["window"] = 32
    cfg["model"]["params"].update(hidden=8, cnn_channels=4, epochs=2, batch_size=16)
    path = fake_env / "exp017_tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", str(path)]) == 0
    assert main(["train", "--exp", str(path), "--no-log"]) == 0
    assert main(["predict", "--exp", str(path)]) == 0
    model = load_config(str(path)).experiment_dir / "model.joblib"
    import joblib

    state = joblib.load(model)["models"]["full"]["folds"][0]
    assert len(state["tof_layout"]) > 0


def test_random_crop_keeps_a_contiguous_part_at_the_window_end():
    from cmi_wrist_sensor.models.seq_nn import DEFAULTS, augment

    torch.manual_seed(0)
    b, t = 6, 20
    lengths = [20, 15, 8, 3, 20, 12]
    mask = torch.zeros(b, t, dtype=torch.bool)
    for i, n in enumerate(lengths):
        mask[i, t - n :] = True
    # Each real sample carries its own position, so the crop can be read back.
    x = (
        torch.arange(t, dtype=torch.float32)
        .expand(b, t)
        .clone()
        .masked_fill(~mask, 0.0)[:, :, None]
    )
    phase = torch.where(mask, 1, -1)
    y = torch.zeros(b, dtype=torch.long)
    params = {**DEFAULTS, "aug_crop_prob": 1.0, "aug_crop_min": 0.5, "aug_crop_end_shift": 0.2}
    for _ in range(30):
        ax, am, ap = augment(x, mask, phase, y, params)
        for i, n in enumerate(lengths):
            kept = int(am[i].sum())
            assert am[i, t - kept :].all() and not am[i, : t - kept].any()
            assert max(1, round(0.5 * n) - 1) <= kept <= n
            vals = ax[i, am[i], 0]
            assert torch.equal(vals, torch.arange(vals[0], vals[0] + kept))  # contiguous, in order
            assert vals[-1] >= t - 1 - int(0.2 * n)  # ends close to the true end
            assert (ax[i, ~am[i]] == 0).all() and (ap[i, ~am[i]] == -1).all()


def test_model_seed_overrides_the_cv_seed(fake_env, monkeypatch):
    from cmi_wrist_sensor.models import seq_nn

    seen = []
    original = seq_nn.cross_validate

    def spy(w, y, fold, model_cfg, seed):
        seen.append(seed)
        return original(w, y, fold, model_cfg, seed)

    monkeypatch.setattr(seq_nn, "cross_validate", spy)
    cfg = yaml.safe_load(resolve_config("exp020", "exp").read_text())
    assert cfg["model"]["seed"] == 43
    cfg["experiment"]["name"] = "exp020_tiny"
    cfg["features"]["window"] = 48
    cfg["model"]["params"].update(hidden=16, cnn_channels=8, epochs=1, batch_size=16)
    cfg["model"]["params"]["tof_frames"] = False
    path = fake_env / "exp020_tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", str(path)]) == 0
    assert main(["train", "--exp", str(path), "--no-log"]) == 0
    assert seen and set(seen) == {43}


def test_vector_groups_skip_quaternions():
    from cmi_wrist_sensor.models.seq_nn import vector_groups

    names = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z", "acc_mag", "tilt_x"]
    names += ["tilt_y", "tilt_z", "thm_1"]
    assert vector_groups(names) == [[0, 1, 2], [8, 9, 10]]


def test_rotate_vectors_keeps_norms_and_padding():
    from cmi_wrist_sensor.models.seq_nn import random_rotations, rotate_vectors

    torch.manual_seed(0)
    rot = random_rotations(50, 15.0)
    assert torch.allclose(rot @ rot.transpose(1, 2), torch.eye(3).expand(50, 3, 3), atol=1e-5)
    angle = torch.arccos(((rot.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1))
    assert float(angle.max()) <= np.radians(15.0) + 1e-4

    x, mask, _, _ = _batch(c=7)
    mean = np.array([1.0, -2.0, 0.5, 3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    std = np.array([2.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    groups = [[0, 1, 2], [4, 5, 6]]
    out = rotate_vectors(x, mask, groups, mean, std, prob=1.0, max_deg=30.0)
    for idx in groups:
        m, s = torch.tensor(mean[idx]), torch.tensor(std[idx])
        before = (x[:, :, idx] * s + m)[mask].norm(dim=-1)
        after = (out[:, :, idx] * s + m)[mask].norm(dim=-1)
        assert torch.allclose(before, after, atol=1e-4)
    assert torch.equal(out[:, :, 3], x[:, :, 3])  # not a vector channel
    assert not out[~mask].any()
    assert not torch.equal(out, x)
    assert torch.equal(rotate_vectors(x, mask, groups, mean, std, prob=0.0, max_deg=30.0), x)
