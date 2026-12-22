"""A tiny synthetic competition with the same column layout as the real one (no real data).

Each gesture has its own acceleration pattern, so a working pipeline must score well.
Thermopile/ToF columns are filled for some sequences and all-missing for others, like the
hidden test set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = ["Above ear - pull hair", "Neck - scratch", "Cheek - pinch skin"]
NON_TARGET = ["Wave hello", "Text on phone", "Drink from bottle/cup"]
N_TOF_SENSORS, N_TOF_PIXELS = 5, 4  # the real device has 64 pixels per ToF sensor


def _sequence(rng, sid, subject, gesture, k, with_extra) -> pd.DataFrame:
    n = int(rng.integers(40, 70))
    t = np.linspace(0, 1, n)
    phase = np.where(
        t < 0.3,
        "Relaxes and moves hand to target location",
        np.where(t < 0.45, "Hand at target location", "Performs gesture"),
    )
    rows = {
        "row_id": [f"{sid}_{i}" for i in range(n)],
        "sequence_id": sid,
        "sequence_type": "Target" if gesture in TARGET else "Non-Target",
        "sequence_counter": np.arange(n),
        "subject": subject,
        "gesture": gesture,
        "orientation": "Seated Straight",
        "behavior": phase,
        "phase": np.where(phase == "Performs gesture", "Gesture", "Transition"),
        "acc_x": np.sin(2 * np.pi * (k + 1) * t) + 0.1 * rng.standard_normal(n),
        "acc_y": np.cos(2 * np.pi * (k + 1) * t) + 0.1 * rng.standard_normal(n),
        "acc_z": 9.8 + 0.5 * k + 0.1 * rng.standard_normal(n),
    }
    for q in "wxyz":
        rows[f"rot_{q}"] = 0.1 * k + 0.05 * rng.standard_normal(n)
    for i in range(1, 6):
        rows[f"thm_{i}"] = (28 + k + rng.standard_normal(n)) if with_extra else np.nan
    for s in range(1, N_TOF_SENSORS + 1):
        for p in range(N_TOF_PIXELS):
            vals = rng.integers(20, 200, n).astype(float)
            vals[rng.random(n) < 0.2] = -1  # no response
            rows[f"tof_{s}_v{p}"] = vals if with_extra else np.nan
    return pd.DataFrame(rows)


def make_fake_competition(root: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    gestures = TARGET + NON_TARGET
    parts, i = [], 0
    for subject in range(6):
        for _ in range(2):
            for k, g in enumerate(gestures):
                parts.append(
                    _sequence(
                        rng, f"SEQ_{i:06d}", f"SUBJ_{subject:03d}", g, k, with_extra=(i % 2 == 0)
                    )
                )
                i += 1
    train = pd.concat(parts, ignore_index=True)
    train.to_csv(root / "train.csv", index=False)
    demo = {"adult_child": 1, "age": 30, "sex": 0, "height_cm": 170.0}
    pd.DataFrame(
        [{"subject": f"SUBJ_{k:03d}", **demo, "handedness": int(k != 0)} for k in range(6)]
    ).to_csv(root / "train_demographics.csv", index=False)
    pd.DataFrame([{"subject": "SUBJ_T", **demo, "handedness": 0}]).to_csv(
        root / "test_demographics.csv", index=False
    )
    test = pd.concat(
        [
            _sequence(rng, f"SEQ_T{j:05d}", "SUBJ_T", gestures[j], j, j % 2 == 0)
            for j in range(len(gestures))
        ],
        ignore_index=True,
    )
    # Same as the real test.csv: no labels and no phase columns.
    test.drop(columns=["sequence_type", "gesture", "orientation", "behavior", "phase"]).to_csv(
        root / "test.csv", index=False
    )
    return root
