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
