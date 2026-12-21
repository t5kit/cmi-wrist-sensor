"""Evaluation metric (FROZEN: this is the yardstick for every score; do not change it).

score = mean of
  (1) binary F1: is the gesture a target (BFRB-like) gesture or not
  (2) macro F1 over gestures, with every non-target gesture collapsed into one class
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from sklearn.metrics import f1_score


def collapse(labels: Iterable[str], target_gestures: set[str], non_target_label: str) -> list[str]:
    return [g if g in target_gestures else non_target_label for g in labels]


def cmi_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    target_gestures: Iterable[str],
    non_target_label: str = "non_target",
) -> float:
    targets = set(target_gestures)
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} vs {len(y_pred)}")
    if not y_true:
        raise ValueError("nothing to score")
    true_bin = [g in targets for g in y_true]
    pred_bin = [g in targets for g in y_pred]
    binary = f1_score(true_bin, pred_bin, pos_label=True, zero_division=0)
    true_c = collapse(y_true, targets, non_target_label)
    pred_c = collapse(y_pred, targets, non_target_label)
    classes = sorted(set(true_c) | set(pred_c))
    macro = f1_score(true_c, pred_c, labels=classes, average="macro", zero_division=0)
    return float(0.5 * (binary + macro))
