from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fakes import make_fake_competition  # noqa: E402


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Synthetic competition files plus paths pointing into tmp_path; runs from tmp_path."""
    data = tmp_path / "raw"
    data.mkdir()
    make_fake_competition(data)
    monkeypatch.setenv("CMI_DATA_ROOT", str(data))
    monkeypatch.setenv("CMI_PROCESSED_ROOT", str(tmp_path / "processed"))
    monkeypatch.setenv("CMI_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.chdir(tmp_path)
    return tmp_path
