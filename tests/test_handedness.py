"""Mirroring left-handed recordings: what changes, what does not, and that it is reversible."""

import numpy as np
import pandas as pd
import pytest

from cmi_wrist_sensor.cli import main
from cmi_wrist_sensor.config import load_config
from cmi_wrist_sensor.handedness import mirror, mirror_left_handed
from cmi_wrist_sensor.predict import Predictor

MIRROR = {"negate": ["acc_x", "rot_y"], "swap": [["thm_3", "thm_5"], ["tof_3", "tof_5"]]}


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject": ["L", "R"],
            "acc_x": [1.0, 1.0],
            "acc_y": [2.0, 2.0],
            "rot_y": [0.5, 0.5],
            "thm_3": [30.0, 30.0],
            "thm_5": [25.0, 25.0],
            "tof_3_v0": [10.0, 10.0],
            "tof_3_v1": [11.0, 11.0],
            "tof_5_v0": [50.0, 50.0],
            "tof_5_v1": [np.nan, np.nan],
        }
    )


def test_mirror_changes_only_selected_rows_and_is_an_involution():
    df = _frame()
    rows = df["subject"].eq("L")
    out = mirror(df, MIRROR, rows)
    left, right = out.iloc[0], out.iloc[1]
    assert left["acc_x"] == -1.0 and left["rot_y"] == -0.5 and left["acc_y"] == 2.0
    assert (left["thm_3"], left["thm_5"]) == (25.0, 30.0)
    assert left["tof_3_v0"] == 50.0 and np.isnan(left["tof_3_v1"]) and left["tof_5_v1"] == 11.0
    pd.testing.assert_series_equal(right, df.iloc[1])
    pd.testing.assert_frame_equal(mirror(out, MIRROR, rows), df)


def test_mirror_skips_absent_sensors():
    df = _frame().drop(columns=["thm_3", "thm_5", "tof_3_v0", "tof_3_v1", "tof_5_v0", "tof_5_v1"])
    out = mirror(df, MIRROR)
    assert (out["acc_x"] == -1.0).all()


def test_mismatched_swap_is_refused():
    df = _frame().drop(columns=["tof_5_v1"])
    with pytest.raises(ValueError, match="do not correspond"):
        mirror(df, MIRROR)


def test_left_handed_subjects_follow_demographics(fake_env):
    cfg = load_config("exp001")
    df = _frame()
    demo = pd.DataFrame({"subject": ["L", "R"], "handedness": [0, 1]})
    out = mirror_left_handed(df, demo, cfg)
    assert out.loc[0, "acc_x"] == -1.0 and out.loc[1, "acc_x"] == 1.0


def test_exp001_end_to_end_and_predictor_needs_demographics(fake_env):
    assert main(["split"]) == 0
    assert main(["preprocess", "--exp", "exp001"]) == 0
    assert main(["train", "--exp", "exp001", "--no-log"]) == 0
    assert main(["predict", "--exp", "exp001"]) == 0
    cfg = load_config("exp001")
    predictor = Predictor(cfg.experiment_dir / "model.joblib", cfg.raw)
    test = pd.read_csv(fake_env / "raw" / "test.csv")
    seq = test[test["sequence_id"] == test["sequence_id"].iloc[0]]
    demo = pd.read_csv(fake_env / "raw" / "test_demographics.csv")
    assert isinstance(predictor.predict_one(seq, demo), str)
    with pytest.raises(ValueError, match="demographics"):
        predictor.predict_one(seq)


def test_flip_frames_mirror_pixels_and_stay_an_involution():
    import numpy as np
    import pandas as pd

    from cmi_wrist_sensor.handedness import mirror

    pix = {f"tof_{s}_v{k}": [float(100 * s + k)] for s in (1, 3, 5) for k in range(64)}
    df = pd.DataFrame(pix)
    cfg = {
        "swap": [["tof_3", "tof_5"]],
        "flip_frames": {"tof_1": "cols", "tof_3": "rows", "tof_5": "rows"},
    }
    out = mirror(df, cfg)
    assert out["tof_1_v0"].iloc[0] == 107 and out["tof_1_v7"].iloc[0] == 100  # row 0 reversed
    assert out["tof_3_v0"].iloc[0] == 500 + 56  # from tof_5, bottom row moved to the top
    np.testing.assert_array_equal(mirror(out, cfg).to_numpy(), df.to_numpy())


def test_swapped_sensors_must_flip_alike():
    import pandas as pd
    import pytest

    from cmi_wrist_sensor.handedness import mirror

    df = pd.DataFrame({f"tof_{s}_v{k}": [1.0] for s in (3, 5) for k in range(64)})
    cfg = {"swap": [["tof_3", "tof_5"]], "flip_frames": {"tof_3": "rows", "tof_5": "cols"}}
    with pytest.raises(ValueError, match="same way"):
        mirror(df, cfg)
