"""Reading the competition CSVs and describing the sensor columns. No data is stored here."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cmi_wrist_sensor.config import Config


@dataclass(frozen=True)
class SensorColumns:
    imu: list[str]
    thm: list[str]
    tof: list[str]

    @property
    def extra(self) -> list[str]:
        """Thermopile + ToF: the sensors missing in half of the hidden test set."""
        return self.thm + self.tof


def sensor_columns(columns: list[str], cfg: Config) -> SensorColumns:
    c = cfg["columns"]
    imu = [col for col in columns if col.startswith(tuple(c["imu_prefixes"]))]
    thm = [col for col in columns if col.startswith(c["thm_prefix"])]
    tof = [col for col in columns if col.startswith(c["tof_prefix"])]
    return SensorColumns(imu=imu, thm=thm, tof=tof)


def load_train(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_path("train_csv"))
    return df.sort_values([cfg["columns"]["sequence_id"], cfg["columns"]["order"]], kind="stable")


def load_demographics(cfg: Config, split: str = "train") -> pd.DataFrame:
    """One row per subject; split is "train" or "test"."""
    return pd.read_csv(cfg.data_path(f"{split}_demographics_csv"))


def maybe_mirror(df: pd.DataFrame, cfg: Config, split: str = "train") -> pd.DataFrame:
    """Apply `preprocess.mirror_left_handed` when the experiment asks for it."""
    if not (cfg.get("preprocess") or {}).get("mirror_left_handed"):
        return df
    from cmi_wrist_sensor.handedness import mirror_left_handed

    return mirror_left_handed(df, load_demographics(cfg, split), cfg)


def sequence_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per sequence: sequence_id, subject, gesture, sequence_type (as available)."""
    c = cfg["columns"]
    keep = [c["sequence_id"], c["subject"], c["target"], c["sequence_type"]]
    keep = [k for k in keep if k in df.columns]
    seqs = df[keep].drop_duplicates(c["sequence_id"]).reset_index(drop=True)
    return seqs.rename(
        columns={
            c["sequence_id"]: "sequence_id",
            c["subject"]: "subject",
            c["target"]: "gesture",
            c["sequence_type"]: "sequence_type",
        }
    )


def target_gestures(seqs: pd.DataFrame) -> list[str]:
    """Gestures marked as BFRB-like ("Target") in the training data."""
    is_target = seqs["sequence_type"].astype(str).str.lower().eq("target")
    return sorted(seqs.loc[is_target, "gesture"].unique().tolist())


def has_extra_sensors(seq_df: pd.DataFrame, cols: SensorColumns) -> bool:
    """False when every thermopile and ToF value in the sequence is missing."""
    if not cols.extra:
        return False
    return bool(seq_df[cols.extra].notna().to_numpy().any())
