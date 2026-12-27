"""Seed ensembles: members' fold models are pooled; members that differ are refused."""

import json

import numpy as np
import pytest

from cmi_wrist_sensor import kaggle_submit
from cmi_wrist_sensor.config import load_config
from cmi_wrist_sensor.predict import merge_bundles, model_paths
from cmi_wrist_sensor.train import run_cv


def _bundle(tag: str, names=("a", "b")) -> dict:
    model = {"kind": "sequence", "classes": np.array(["x", "y"]), "names": list(names)}
    return {
        "models": {
            v: {**model, "folds": [f"{tag}-{v}-{k}" for k in range(2)]} for v in ("imu", "full")
        },
        "features": {"window": 8},
        "columns": {"sequence_id": "sequence_id"},
        "preprocess": {"mirror_left_handed": True},
        "device": {},
    }


def test_merge_pools_every_fold_model():
    merged = merge_bundles([_bundle("s42"), _bundle("s43")])
    assert merged["models"]["imu"]["folds"] == ["s42-imu-0", "s42-imu-1", "s43-imu-0", "s43-imu-1"]
    assert len(merged["models"]["full"]["folds"]) == 4


def test_merge_refuses_members_that_differ():
    other = _bundle("s43")
    other["features"] = {"window": 16}
    with pytest.raises(ValueError, match="features"):
        merge_bundles([_bundle("s42"), other])
    with pytest.raises(ValueError, match="channels"):
        merge_bundles([_bundle("s42"), _bundle("s43", names=("a", "c"))])


def test_ensemble_config_uses_its_members(fake_env, monkeypatch, tmp_path):
    cfg = load_config("exp021")
    paths = model_paths(cfg)
    assert [p.parent.name for p in paths] == cfg["ensemble"]["members"]
    with pytest.raises(ValueError, match="trains nothing"):
        run_cv(cfg)

    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    fake_wheel = tmp_path / "cmi_wrist_sensor-0.0.0-py3-none-any.whl"
    fake_wheel.write_bytes(b"not a real wheel")
    out = kaggle_submit.build_submission(cfg, "exp021", wheel=fake_wheel)
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == [
        "someone/cmi-exp019-seq-crop-min30",
        "someone/cmi-exp020-seq-crop-min30-seed43",
    ]
    script = (out / "submission.py").read_text()
    assert "exp020_seq_crop_min30_seed43" in script and "someone" not in script
