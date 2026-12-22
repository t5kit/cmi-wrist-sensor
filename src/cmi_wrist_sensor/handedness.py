"""Map recordings from the left wrist onto the right wrist, so one model sees one geometry.

The device on the left wrist is the mirror image of the device on the right wrist. The mirror
is described per device in `device.mirror` (configs/base.yaml):

  negate  channels whose sign flips (acceleration along the mirrored axis and the quaternion
          components that change under the mirror)
  swap    pairs of sensors that trade places (e.g. the left and right thermopiles); a name
          matches the column itself or every column that starts with "<name>_"

Applying the mirror twice gives the original recording back.
"""

from __future__ import annotations

import pandas as pd

from cmi_wrist_sensor.config import Config


def _matching(columns: list[str], name: str) -> list[str]:
    return [c for c in columns if c == name or c.startswith(name + "_")]


def mirror(df: pd.DataFrame, mirror_cfg: dict, rows: pd.Series | None = None) -> pd.DataFrame:
    """Mirror the given rows (all rows if `rows` is None). Missing columns are skipped."""
    out = df.copy()
    rows = (
        pd.Series(True, index=df.index)
        if rows is None
        else rows.reindex(df.index, fill_value=False)
    )
    if not rows.any():
        return out
    cols = list(df.columns)
    for name in mirror_cfg.get("negate", []):
        if name in out.columns:
            out.loc[rows, name] = -out.loc[rows, name]
    for a, b in mirror_cfg.get("swap", []):
        ca, cb = _matching(cols, a), _matching(cols, b)
        sa = {c[len(a) :]: c for c in ca}
        sb = {c[len(b) :]: c for c in cb}
        if set(sa) != set(sb):
            raise ValueError(f"cannot swap {a!r} and {b!r}: their columns do not correspond")
        left, right = [sa[s] for s in sorted(sa)], [sb[s] for s in sorted(sa)]
        values = out.loc[rows, left + right].to_numpy(copy=True)
        out.loc[rows, left] = values[:, len(left) :]
        out.loc[rows, right] = values[:, : len(left)]
    return out


def left_handed_rows(df: pd.DataFrame, demographics: pd.DataFrame, cfg: Config) -> pd.Series:
    """True for rows whose subject is left-handed. Subjects without demographics count as right."""
    c = cfg["columns"]
    hand = demographics.set_index(c["subject"])[c["handedness"]]
    return df[c["subject"]].map(hand).eq(c["left_handed_value"])


def mirror_left_handed(df: pd.DataFrame, demographics: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return mirror(df, cfg["device"]["mirror"], left_handed_rows(df, demographics, cfg))
