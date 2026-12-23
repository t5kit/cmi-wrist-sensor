"""The generated Kaggle job: metadata is private / CPU / offline, and the script runs end to end."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cmi_wrist_sensor import kaggle_job
from cmi_wrist_sensor.cli import main
from cmi_wrist_sensor.config import load_config


@pytest.fixture
def built_job(fake_env, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    assert main(["split"]) == 0
    fake_wheel = tmp_path / "cmi_wrist_sensor-0.0.0-py3-none-any.whl"
    fake_wheel.write_bytes(b"not a real wheel")
    cfg = load_config("exp000")
    return cfg, kaggle_job.build_job(cfg, "exp000", wheel=fake_wheel)


def test_metadata_is_private_cpu_and_offline(built_job):
    _, out = built_job
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/cmi-exp000-stats-hgb"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert meta["competition_sources"] == ["cmi-detect-behavior-with-sensor-data"]
    assert meta["dataset_sources"] == ["someone/cmi-wrist-sensor-deps"]


def test_job_script_runs_and_its_output_imports(built_job, fake_env):
    cfg, out = built_job
    work = fake_env / "kaggle_working"
    work.mkdir()
    env = {
        **os.environ,
        "CMI_JOB_WORKDIR": str(work),
        "CMI_JOB_SKIP_INSTALL": "1",  # the package is already installed here
        "CMI_PROCESSED_ROOT": str(work / "processed"),
        "CMI_OUTPUT_ROOT": str(work / "outputs"),
    }
    subprocess.run([sys.executable, str(out / "job.py")], check=True, env=env)
    assert not (work / "processed").exists()

    record = kaggle_job.import_output(cfg, work, results_path=fake_env / "results.jsonl")
    assert set(record["config"]["scores"]) == {"cv_imu", "cv_full", "cv_mixed"}
    assert (cfg.experiment_dir / "model.joblib").exists()


def test_job_stops_when_folds_differ(built_job, fake_env):
    _, out = built_job
    script = out / "job.py"
    text = script.read_text()
    marker = "FOLDS_SHA256 = '"
    start = text.index(marker) + len(marker)
    script.write_text(text[:start] + "0" * 64 + text[start + 64 :])
    work = fake_env / "kaggle_working"
    work.mkdir()
    env = {
        **os.environ,
        "CMI_JOB_WORKDIR": str(work),
        "CMI_JOB_SKIP_INSTALL": "1",
        "CMI_PROCESSED_ROOT": str(work / "processed"),
        "CMI_OUTPUT_ROOT": str(work / "outputs"),
    }
    proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "differs" in proc.stderr
    assert not (Path(env["CMI_OUTPUT_ROOT"]) / out.name).exists()  # train never ran


def test_gpu_needs_an_explicit_flag(fake_env, monkeypatch, capsys):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    called = []
    monkeypatch.setattr(kaggle_job, "_kaggle", lambda *a: called.append(a) or 0)
    monkeypatch.setattr(kaggle_job, "build_job", lambda cfg, exp: Path("x"))
    cfg = load_config("exp010")
    assert kaggle_job.push_job(cfg, "exp010") == 1
    assert not called and "--gpu" in capsys.readouterr().out
    assert kaggle_job.push_job(cfg, "exp010", gpu=True) == 0
    assert called[-1][-2:] == ("--accelerator", "NvidiaTeslaT4")
    assert kaggle_job.push_job(load_config("exp002"), "exp002", gpu=True) == 1
