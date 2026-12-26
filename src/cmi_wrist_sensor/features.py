"""Per-sequence features from a variable-length multichannel sensor recording.

The functions here are generic: they work for any wrist-worn device that records an IMU
plus optional extra sensors, with missing values allowed anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cmi_wrist_sensor import imu
from cmi_wrist_sensor.data import SensorColumns

STAT_FUNCS = {
    "mean": lambda a: np.nanmean(a, axis=0),
    "std": lambda a: np.nanstd(a, axis=0),
    "min": lambda a: np.nanmin(a, axis=0),
    "max": lambda a: np.nanmax(a, axis=0),
    "first": lambda a: a[0],
    "last": lambda a: a[-1],
}


def _summarize(
    values: np.ndarray, names: list[str], stats: list[str], prefix: str
) -> dict[str, float]:
    out: dict[str, float] = {}
    if len(values) == 0:
        return {f"{prefix}{n}_{s}": np.nan for n in names for s in stats}
    with np.errstate(all="ignore"), _quiet_nan_warnings():
        for s in stats:
            vals = STAT_FUNCS[s](values)
            for n, v in zip(names, np.atleast_1d(vals), strict=True):
                out[f"{prefix}{n}_{s}"] = float(v)
    return out


class _quiet_nan_warnings:
    """All-NaN columns are expected (missing sensors); silence numpy's RuntimeWarning."""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


IMU_DERIVED = ("linear_acc", "angular_velocity", "jerk")


def derived_imu_channels(
    seq: pd.DataFrame, which: list[str], device: dict
) -> tuple[list[np.ndarray], list[str]]:
    """Gravity-free acceleration, rotation rate and jerk (see imu.py), each with its norm."""
    unknown = set(which) - set(IMU_DERIVED)
    if unknown:
        raise ValueError(f"unknown imu_derived channels: {sorted(unknown)}")
    acc_cols, quat_cols = device["acc"], device["quat"]
    if not set(acc_cols + quat_cols) <= set(seq.columns):
        return [], []
    acc = seq[acc_cols].to_numpy(dtype=float)
    quat = seq[quat_cols].to_numpy(dtype=float)
    lin = imu.linear_acceleration(acc, quat, float(device.get("gravity", 9.81)))
    blocks: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, v: np.ndarray) -> None:
        blocks.append(np.column_stack([v, np.linalg.norm(v, axis=1)]))
        names.extend([f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_mag"])

    if "linear_acc" in which:
        add("lin_acc", lin)
    if "angular_velocity" in which:
        add("ang_vel", imu.angular_velocity(quat))
    if "jerk" in which:
        add("jerk", imu.jerk(lin))
    return blocks, names


def channels(
    seq: pd.DataFrame,
    cols: SensorColumns,
    *,
    use_extra: bool,
    imu_magnitude: bool,
    tof_no_response: float,
    imu_derived: list[str] | tuple[str, ...] = (),
    device: dict | None = None,
    tof_pixels: bool = False,
    imu_orientation: str = "quaternion",
) -> tuple[np.ndarray, list[str]]:
    """Channel matrix (time, channels) and channel names for one sequence.

    ToF pixels are reduced to per-sensor mean and min distance over responding pixels, which
    keeps the feature count manageable and is robust to individual dead pixels. With
    `tof_pixels`, every pixel is also kept as its own channel (`<sensor>_v<k>`, pixel order
    k = 0..63 as in the data; no-response pixels become missing), for models that read each
    sensor's frame as an image.

    `imu_orientation`: "quaternion" keeps the raw orientation channels; "tilt" replaces them
    with world up in device coordinates (`tilt_x/y/z`), dropping the heading.
    """
    if imu_orientation not in ("quaternion", "tilt"):
        raise ValueError(f"imu_orientation must be 'quaternion' or 'tilt', not {imu_orientation!r}")
    raw = list(cols.imu)
    if imu_orientation == "tilt":
        quat = list((device or {}).get("quat", []))
        raw = [c for c in raw if c not in quat]
    blocks, names = [seq[raw].to_numpy(dtype=float)], raw
    if imu_orientation == "tilt" and quat and set(quat) <= set(seq.columns):
        blocks.append(imu.tilt(seq[quat].to_numpy(dtype=float)))
        names = names + ["tilt_x", "tilt_y", "tilt_z"]
    acc = [c for c in cols.imu if c.startswith("acc_")]
    if imu_magnitude and acc:
        blocks.append(np.linalg.norm(seq[acc].to_numpy(dtype=float), axis=1, keepdims=True))
        names.append("acc_mag")
    if imu_derived:
        blocks_d, names_d = derived_imu_channels(seq, list(imu_derived), device or {})
        blocks += blocks_d
        names += names_d
    if use_extra:
        if cols.thm:
            blocks.append(seq[cols.thm].to_numpy(dtype=float))
            names += cols.thm
        sensors = sorted({c.split("_v")[0] for c in cols.tof})
        for sensor in sensors:
            pix = seq[[c for c in cols.tof if c.startswith(sensor + "_v")]].to_numpy(dtype=float)
            pix = np.where(pix == tof_no_response, np.nan, pix)
            with _quiet_nan_warnings():
                blocks.append(np.stack([np.nanmean(pix, axis=1), np.nanmin(pix, axis=1)], axis=1))
            names += [f"{sensor}_mean", f"{sensor}_min"]
        if tof_pixels:
            for sensor in sensors:
                px = sorted(
                    (c for c in cols.tof if c.startswith(sensor + "_v")),
                    key=lambda c: int(c.rsplit("_v", 1)[1]),
                )
                pix = seq[px].to_numpy(dtype=float)
                blocks.append(np.where(pix == tof_no_response, np.nan, pix))
                names += px
    return np.concatenate(blocks, axis=1), names


def sequence_features(
    seq: pd.DataFrame,
    cols: SensorColumns,
    features_cfg: dict,
    *,
    use_extra: bool,
    phase_column: str | None,
    tof_no_response: float,
    phase_value: str = "Gesture",
    device: dict | None = None,
) -> dict[str, float]:
    stats = list(features_cfg["stats"])
    values, names = channels(
        seq,
        cols,
        use_extra=use_extra,
        imu_magnitude=bool(features_cfg.get("imu_magnitude", True)),
        tof_no_response=tof_no_response,
        imu_derived=features_cfg.get("imu_derived") or (),
        device=device,
        tof_pixels=bool(features_cfg.get("tof_pixels", False)),
        imu_orientation=features_cfg.get("imu_orientation", "quaternion"),
    )
    feats = {"seq_len": float(len(seq))}
    feats.update(_summarize(values, names, stats, "all_"))
    if features_cfg.get("gesture_phase_stats") and phase_column and phase_column in seq.columns:
        mask = seq[phase_column].astype(str).eq(phase_value).to_numpy()
        feats["gesture_len"] = float(mask.sum())
        feats.update(_summarize(values[mask], names, stats, "gest_"))
    return feats


def check_available_at_inference(features_cfg: dict, columns_cfg: dict) -> None:
    """Fail early if the features would use a column that test data does not have.

    Such features are real in training and all-missing at prediction time, so CV would
    look fine while the submission silently degrades.
    """
    train_only = set(columns_cfg.get("train_only", []))
    phase = columns_cfg.get("phase")
    if features_cfg.get("gesture_phase_stats") and phase in train_only:
        raise ValueError(
            f"features.gesture_phase_stats needs the {phase!r} column, which is not available "
            "at inference (columns.train_only). Set gesture_phase_stats: false."
        )


def build_feature_table(
    df: pd.DataFrame,
    cols: SensorColumns,
    features_cfg: dict,
    *,
    sequence_column: str,
    phase_column: str | None,
    use_extra: bool,
    tof_no_response: float,
    phase_value: str = "Gesture",
    device: dict | None = None,
) -> pd.DataFrame:
    """One row per sequence (index = sequence id)."""
    rows = {
        sid: sequence_features(
            g,
            cols,
            features_cfg,
            use_extra=use_extra,
            phase_column=phase_column,
            tof_no_response=tof_no_response,
            phase_value=phase_value,
            device=device,
        )
        for sid, g in df.groupby(sequence_column, sort=True)
    }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()
