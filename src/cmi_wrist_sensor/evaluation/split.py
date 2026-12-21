"""CV split (FROZEN: this is the yardstick for every score; do not change it).

Sequences are grouped by subject so that a person never appears in both training and
validation, and stratified by gesture to keep the class balance across folds.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_folds(seqs: pd.DataFrame, *, n_splits: int, seed: int) -> pd.DataFrame:
    """seqs: one row per sequence with columns sequence_id, subject, gesture.

    Returns columns sequence_id, fold. Subject ids are not written to the folds file.
    """
    n_splits = min(n_splits, seqs["subject"].nunique())
    if n_splits < 2:
        raise ValueError("need at least 2 subjects to build folds")
    out = seqs[["sequence_id"]].copy()
    out["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, va) in enumerate(splitter.split(seqs, seqs["gesture"], groups=seqs["subject"])):
        out.iloc[va, out.columns.get_loc("fold")] = fold
    return out.sort_values("sequence_id").reset_index(drop=True)


def check_no_group_leak(seqs: pd.DataFrame, folds: pd.DataFrame) -> None:
    merged = seqs[["sequence_id", "subject"]].merge(folds, on="sequence_id", how="left")
    if merged["fold"].isna().any() or (merged["fold"] < 0).any():
        raise ValueError("some sequences have no fold")
    if (merged.groupby("subject")["fold"].nunique() > 1).any():
        raise ValueError("a subject spans more than one fold")
