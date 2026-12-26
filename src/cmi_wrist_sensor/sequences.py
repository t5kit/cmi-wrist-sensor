"""Fixed-length windows of per-sample channels, the input of the sequence models.

Each sequence becomes its last `window` samples (the gesture is performed at the end of every
sequence), left-padded when shorter, with a mask that marks real samples. The channels are the
same as for the summary-statistics features (`features.channels`), so preprocessing choices such
as mirroring and derived IMU channels apply to both model families.

Train-only labels are kept as auxiliary targets, never as inputs: the per-sample phase
(1 = gesture, 0 = transition, -1 = unknown or padding) and the orientation of the sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cmi_wrist_sensor.data import SensorColumns
from cmi_wrist_sensor.features import channels


@dataclass
class Windows:
    ids: np.ndarray  # (n,) sequence ids as str
    x: np.ndarray  # (n, window, channels) float32, NaN where missing, 0 in padding
    mask: np.ndarray  # (n, window) bool, True for real samples
    names: list[str]  # channel names
    phase: np.ndarray | None = None  # (n, window) int8
    orientation: np.ndarray | None = None  # (n,) str

    def take(self, idx: np.ndarray) -> Windows:
        return Windows(
            ids=self.ids[idx],
            x=self.x[idx],
            mask=self.mask[idx],
            names=self.names,
            phase=None if self.phase is None else self.phase[idx],
            orientation=None if self.orientation is None else self.orientation[idx],
        )


def to_window(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Last `window` rows of (time, channels), left-padded with zeros; and the real-sample mask."""
    t, c = values.shape
    out = np.zeros((window, c), dtype=np.float32)
    mask = np.zeros(window, dtype=bool)
    n = min(t, window)
    if n:
        out[window - n :] = values[t - n :]
        mask[window - n :] = True
    return out, mask


def sequence_channels(
    seq: pd.DataFrame,
    cols: SensorColumns,
    features_cfg: dict,
    *,
    use_extra: bool,
    device: dict,
    tof_no_response: float,
) -> tuple[np.ndarray, list[str]]:
    return channels(
        seq,
        cols,
        use_extra=use_extra,
        imu_magnitude=bool(features_cfg.get("imu_magnitude", True)),
        tof_no_response=tof_no_response,
        imu_derived=features_cfg.get("imu_derived") or (),
        tof_pixels=bool(features_cfg.get("tof_pixels", False)),
        imu_orientation=features_cfg.get("imu_orientation", "quaternion"),
        device=device,
    )


def build_windows(
    df: pd.DataFrame,
    cols: SensorColumns,
    features_cfg: dict,
    columns_cfg: dict,
    *,
    use_extra: bool,
    device: dict,
) -> Windows:
    window = int(features_cfg["window"])
    sid, phase_col = columns_cfg["sequence_id"], columns_cfg.get("phase")
    orient_col = columns_cfg.get("orientation")
    phase_value = columns_cfg.get("phase_gesture_value", "Gesture")
    ids, xs, masks, phases, orients, names = [], [], [], [], [], None
    for key, g in df.groupby(sid, sort=True):
        values, names = sequence_channels(
            g,
            cols,
            features_cfg,
            use_extra=use_extra,
            device=device,
            tof_no_response=columns_cfg["tof_no_response"],
        )
        x, m = to_window(values, window)
        ids.append(str(key))
        xs.append(x)
        masks.append(m)
        if phase_col and phase_col in g.columns:
            p = np.where(g[phase_col].astype(str).eq(phase_value).to_numpy(), 1, 0)
            pw, _ = to_window(p[:, None].astype(np.float32), window)
            phases.append(np.where(m, pw[:, 0], -1).astype(np.int8))
        if orient_col and orient_col in g.columns:
            orients.append(str(g[orient_col].iloc[0]))
    return Windows(
        ids=np.array(ids, dtype=str),
        x=np.stack(xs),
        mask=np.stack(masks),
        names=list(names or []),
        phase=np.stack(phases) if len(phases) == len(ids) and phases else None,
        orientation=np.array(orients, dtype=str) if len(orients) == len(ids) and orients else None,
    )


def save_windows(w: Windows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if w.phase is not None:
        extra["phase"] = w.phase
    if w.orientation is not None:
        extra["orientation"] = w.orientation
    np.savez_compressed(
        path, ids=w.ids, x=w.x, mask=w.mask, names=np.array(w.names, dtype=str), **extra
    )


def load_windows(path: Path) -> Windows:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `cmi preprocess --exp ...` first")
    with np.load(path, allow_pickle=False) as d:
        return Windows(
            ids=d["ids"],
            x=d["x"],
            mask=d["mask"],
            names=d["names"].tolist(),
            phase=d["phase"] if "phase" in d else None,
            orientation=d["orientation"] if "orientation" in d else None,
        )
