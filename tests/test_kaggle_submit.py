"""The generated submission notebook: private, CPU, offline, and reads the training job's output."""

import ast
import json

from cmi_wrist_sensor import kaggle_submit
from cmi_wrist_sensor.config import load_config


def test_submission_metadata_and_script(fake_env, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    fake_wheel = tmp_path / "cmi_wrist_sensor-0.0.0-py3-none-any.whl"
    fake_wheel.write_bytes(b"not a real wheel")
    cfg = load_config("exp000")
    out = kaggle_submit.build_submission(cfg, "exp000", wheel=fake_wheel)
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/cmi-exp000-stats-hgb-sub"
    assert meta["is_private"] is True and meta["enable_internet"] is False
    assert meta["enable_gpu"] is False
    assert meta["kernel_sources"] == ["someone/cmi-exp000-stats-hgb"]  # the model, not re-uploaded
    assert meta["dataset_sources"] == ["someone/cmi-wrist-sensor-deps"]
    script = (out / "submission.py").read_text()
    ast.parse(script)
    assert "KAGGLE_IS_COMPETITION_RERUN" in script and "someone" not in script


def test_submit_needs_a_pushed_version(fake_env, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    cfg = load_config("exp000")
    assert kaggle_submit.submit(cfg) == 1  # nothing pushed: refuses before calling Kaggle
