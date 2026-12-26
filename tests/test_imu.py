"""Derived IMU channels on hand-made rotations with known answers."""

import numpy as np

from cmi_wrist_sensor import imu


def _quat_about_z(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def _quat_about_x(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])


def test_gravity_is_removed_for_any_orientation():
    q = np.stack([_quat_about_x(a) for a in (0.0, 0.7, np.pi / 2, np.pi)])
    # A device at rest measures gravity in its own coordinates: R^T (0, 0, g).
    g = 9.81
    acc = np.einsum("nji,j->ni", imu.rotation_matrices(q), np.array([0.0, 0.0, g]))
    np.testing.assert_allclose(imu.linear_acceleration(acc, q, g), 0.0, atol=1e-9)


def test_angular_velocity_of_a_steady_turn_and_sign_flip():
    q = np.stack([_quat_about_z(0.1 * t) for t in range(5)])
    q[2] *= -1  # the same rotation written with the other sign
    w = imu.angular_velocity(q)
    np.testing.assert_allclose(w[0], 0.0)
    np.testing.assert_allclose(w[1:], [[0.0, 0.0, 0.1]] * 4, atol=1e-9)


def test_missing_quaternion_gives_missing_values():
    q = np.array([[1.0, 0, 0, 0], [np.nan] * 4])
    acc = np.array([[0.0, 0.0, 9.81], [0.0, 0.0, 9.81]])
    lin = imu.linear_acceleration(acc, q, 9.81)
    assert np.isfinite(lin[0]).all() and np.isnan(lin[1]).all()
    assert np.isnan(imu.angular_velocity(q)[1]).all()


def test_jerk():
    x = np.array([[0.0], [1.0], [3.0]])
    np.testing.assert_allclose(imu.jerk(x), [[0.0], [1.0], [2.0]])


def test_exp002_features_include_derived_channels(fake_env):
    import pandas as pd

    from cmi_wrist_sensor.config import load_config
    from cmi_wrist_sensor.data import sensor_columns
    from cmi_wrist_sensor.features import sequence_features

    cfg = load_config("exp002")
    test = pd.read_csv(fake_env / "raw" / "test.csv")
    seq = test[test["sequence_id"] == test["sequence_id"].iloc[0]]
    feats = sequence_features(
        seq,
        sensor_columns(list(seq.columns), cfg),
        cfg["features"],
        use_extra=False,
        phase_column=None,
        tof_no_response=-1,
        device=cfg["device"],
    )
    for name in ("lin_acc_mag", "ang_vel_z", "jerk_mag"):
        assert f"all_{name}_mean" in feats


def test_tilt_is_world_up_in_device_frame_and_mirrors_like_acc_x():
    import numpy as np

    from cmi_wrist_sensor import imu

    np.testing.assert_allclose(imu.tilt(np.array([[1.0, 0, 0, 0]])), [[0, 0, 1]], atol=1e-12)
    rng = np.random.default_rng(0)
    q = rng.standard_normal((50, 4))
    t = imu.tilt(q)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0)
    mirrored = q * np.array([1, 1, -1, -1])  # the configured mirror: negate rot_y, rot_z
    np.testing.assert_allclose(imu.tilt(mirrored), t * np.array([-1, 1, 1]), atol=1e-12)


def test_tilt_channels_replace_the_quaternion():
    import numpy as np
    import pandas as pd

    from cmi_wrist_sensor.data import SensorColumns
    from cmi_wrist_sensor.features import channels

    imu_cols = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
    seq = pd.DataFrame(np.ones((4, 7)), columns=imu_cols)
    cols = SensorColumns(imu=imu_cols, thm=[], tof=[])
    device = {"acc": imu_cols[:3], "quat": imu_cols[3:], "gravity": 9.81}
    kw = dict(use_extra=False, imu_magnitude=False, tof_no_response=-1, device=device)
    _, names = channels(seq, cols, imu_orientation="tilt", **kw)
    assert names == ["acc_x", "acc_y", "acc_z", "tilt_x", "tilt_y", "tilt_z"]
    _, names = channels(seq, cols, **kw)
    assert names == imu_cols
