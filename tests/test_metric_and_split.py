import pandas as pd
import pytest

from cmi_wrist_sensor.evaluation import check_no_group_leak, cmi_f1, make_folds

TARGETS = ["A", "B"]


def test_perfect_score():
    y = ["A", "B", "x", "y"]
    assert cmi_f1(y, y, TARGETS) == pytest.approx(1.0)


def test_non_targets_are_collapsed():
    # Confusing two non-target gestures costs nothing.
    assert cmi_f1(["A", "B", "x", "y"], ["A", "B", "y", "x"], TARGETS) == pytest.approx(1.0)


def test_known_value():
    # binary: all correct -> 1.0; macro over {A, B, non_target}: A=0, B=2/3, non_target=1
    # (true A predicted B) -> macro = (0 + 2/3 + 1) / 3
    score = cmi_f1(["A", "B", "x"], ["B", "B", "x"], TARGETS)
    assert score == pytest.approx(0.5 * (1.0 + (0 + 2 / 3 + 1) / 3))


def test_length_mismatch():
    with pytest.raises(ValueError):
        cmi_f1(["A"], ["A", "B"], TARGETS)


def test_folds_keep_subjects_together():
    seqs = pd.DataFrame(
        {
            "sequence_id": [f"s{i}" for i in range(60)],
            "subject": [f"p{i % 10}" for i in range(60)],
            "gesture": [["A", "B", "x"][i % 3] for i in range(60)],
        }
    )
    folds = make_folds(seqs, n_splits=5, seed=0)
    check_no_group_leak(seqs, folds)
    assert folds["fold"].nunique() == 5
    assert "subject" not in folds.columns  # subject ids are never written out
