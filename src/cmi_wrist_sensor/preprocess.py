"""train.csv -> two per-sequence feature tables (IMU only, and all sensors), cached as npz."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cmi_wrist_sensor.config import Config
from cmi_wrist_sensor.data import load_train, maybe_mirror, sensor_columns
from cmi_wrist_sensor.features import build_feature_table, check_available_at_inference

VIEWS = ("imu", "full")


def cache_path(cfg: Config, view: str) -> Path:
    key = json.dumps(
        {
            "features": cfg["features"],
            "columns": cfg["columns"],
            "preprocess": cfg.get("preprocess") or {},
            "device": cfg.get("device") or {},
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return cfg.processed_root / f"features_{cfg['features']['name']}_{view}_{digest}.npz"


def is_window_features(cfg: Config) -> bool:
    return cfg["features"]["name"] == "sequence_window"


def windows_for(df: pd.DataFrame, cfg: Config, view: str):
    from cmi_wrist_sensor.sequences import build_windows

    check_available_at_inference(cfg["features"], cfg["columns"])
    return build_windows(
        df,
        sensor_columns(list(df.columns), cfg),
        cfg["features"],
        cfg["columns"],
        use_extra=(view == "full"),
        device=cfg.get("device") or {},
    )


def features_for(df: pd.DataFrame, cfg: Config, view: str) -> pd.DataFrame:
    c = cfg["columns"]
    check_available_at_inference(cfg["features"], c)
    cols = sensor_columns(list(df.columns), cfg)
    return build_feature_table(
        df,
        cols,
        cfg["features"],
        sequence_column=c["sequence_id"],
        phase_column=c.get("phase"),
        use_extra=(view == "full"),
        tof_no_response=c["tof_no_response"],
        phase_value=c.get("phase_gesture_value", "Gesture"),
        device=cfg.get("device"),
    )


def save_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        index=np.array(table.index.astype(str), dtype=str),
        columns=np.array(table.columns, dtype=str),
        values=table.to_numpy(dtype=np.float32),
    )


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `cmi preprocess --exp ...` first")
    with np.load(path, allow_pickle=False) as d:
        return pd.DataFrame(d["values"], index=d["index"], columns=d["columns"])


def run_preprocess(cfg: Config, *, overwrite: bool = False) -> dict[str, Path]:
    paths = {v: cache_path(cfg, v) for v in VIEWS}
    if all(p.exists() for p in paths.values()) and not overwrite:
        print(f"[preprocess] caches exist, skipping: {[p.name for p in paths.values()]}")
        return paths
    t0 = time.time()
    df = maybe_mirror(load_train(cfg), cfg, "train")
    for view, path in paths.items():
        if is_window_features(cfg):
            from cmi_wrist_sensor.sequences import save_windows

            w = windows_for(df, cfg, view)
            save_windows(w, path)
            n, t, c = w.x.shape
            print(f"[preprocess] {view}: {n} sequences x {t} samples x {c} channels -> {path}")
            continue
        table = features_for(df, cfg, view)
        save_table(table, path)
        print(
            f"[preprocess] {view}: {table.shape[0]} sequences x {table.shape[1]} features -> {path}"
        )
    print(f"[preprocess] done in {time.time() - t0:.0f}s")
    return paths
