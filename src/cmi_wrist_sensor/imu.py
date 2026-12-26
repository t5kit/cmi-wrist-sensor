"""Physical channels derived from an IMU: acceleration without gravity, rotation rate, jerk.

The orientation quaternion (w, x, y, z) rotates device coordinates into world coordinates, with
gravity along world +z. (Checked on train.csv: subtracting R^T g leaves a median residual of
0.6 m/s^2 out of 9.9; the opposite convention leaves 8.4.) Rows with a missing quaternion give
missing derived values.
"""

from __future__ import annotations

import numpy as np


def _normalize(q: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotation_matrices(q: np.ndarray) -> np.ndarray:
    """(n, 4) quaternions (w, x, y, z) -> (n, 3, 3) device-to-world rotation matrices."""
    w, x, y, z = _normalize(q).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def tilt(q: np.ndarray) -> np.ndarray:
    """World up (+z) in device coordinates: the orientation without the heading.

    The heading (rotation about the vertical) has no fixed reference across recordings, and a
    device-frame mirror cannot map it; the tilt mirrors like any device-frame vector.
    """
    return rotation_matrices(q)[:, 2, :]


def linear_acceleration(acc: np.ndarray, q: np.ndarray, gravity: float) -> np.ndarray:
    """Acceleration in device coordinates with gravity removed."""
    g_device = rotation_matrices(q)[:, 2, :] * gravity  # R^T (0, 0, g) = g * (row 2 of R)
    return acc - g_device


def angular_velocity(q: np.ndarray) -> np.ndarray:
    """Rotation between consecutive samples as a rotation vector in device coordinates
    (radians per sample). The first sample gets zeros."""
    q = _normalize(q)
    out = np.zeros((len(q), 3))
    if len(q) < 2:
        return out
    a, b = q[:-1], q[1:]
    # delta = conj(a) * b
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    dw = aw * bw + ax * bx + ay * by + az * bz
    dx = aw * bx - ax * bw - ay * bz + az * by
    dy = aw * by + ax * bz - ay * bw - az * bx
    dz = aw * bz - ax * by + ay * bx - az * bw
    sign = np.where(dw < 0, -1.0, 1.0)  # q and -q are the same rotation; take the short way
    dw, v = dw * sign, np.stack([dx, dy, dz], axis=1) * sign[:, None]
    norm = np.linalg.norm(v, axis=1)
    angle = 2 * np.arctan2(norm, dw)
    with np.errstate(invalid="ignore", divide="ignore"):
        axis_scale = np.where(norm > 1e-12, angle / norm, 2.0)
    out[1:] = v * axis_scale[:, None]
    return out


def jerk(x: np.ndarray) -> np.ndarray:
    """Difference between consecutive samples (per sample). The first sample gets zeros."""
    out = np.zeros_like(x, dtype=float)
    out[1:] = np.diff(x, axis=0)
    return out
