from __future__ import annotations

import math

import numpy as np

from .calibration import project_uv_batch

ACCEL_SIGMA_MPS2 = 6.0
INITIAL_VELOCITY_SIGMA_MPS = 3.0
PIXEL_SIGMA_U = 4.0
PIXEL_SIGMA_V = 4.0
PIXEL_SIGMA_V_PER_LIFT = 0.25
PARTIAL_PIXEL_SIGMA_V = 14.0
HUBER_K = 2.0
ROBUST_ITERATIONS = 3
MIN_SIGMA_M = 0.03
MODEL_GAP_FRAMES = 12


def measurement_sigma_m(
    foot_uv: tuple[float, float], lift_px: float, partial: bool, matrix: np.ndarray
) -> tuple[float, float]:
    u, v = float(foot_uv[0]), float(foot_uv[1])
    sv = PARTIAL_PIXEL_SIGMA_V if partial else PIXEL_SIGMA_V + PIXEL_SIGMA_V_PER_LIFT * lift_px
    pts = np.array([[u, v], [u + 1.0, v], [u, v + 1.0]], dtype=np.float64)
    xy = project_uv_batch(pts, matrix)
    jac_u = xy[1] - xy[0]
    jac_v = xy[2] - xy[0]
    sx = math.hypot(jac_u[0] * PIXEL_SIGMA_U, jac_v[0] * sv)
    sy = math.hypot(jac_u[1] * PIXEL_SIGMA_U, jac_v[1] * sv)
    return max(MIN_SIGMA_M, sx), max(MIN_SIGMA_M, sy)


def _rts_axis(
    z: np.ndarray, r: np.ndarray, has_meas: np.ndarray, dt: np.ndarray, accel_sigma: float
) -> np.ndarray:
    n = len(z)
    first = int(np.argmax(has_meas))
    pos = np.zeros(n)
    vel = np.zeros(n)
    p00 = np.zeros(n)
    p01 = np.zeros(n)
    p11 = np.zeros(n)
    pp = np.zeros(n)
    pv = np.zeros(n)
    pp00 = np.zeros(n)
    pp01 = np.zeros(n)
    pp11 = np.zeros(n)

    a2 = accel_sigma * accel_sigma
    x, v = float(z[first]), 0.0
    c00, c01, c11 = float(r[first]), 0.0, INITIAL_VELOCITY_SIGMA_MPS**2
    for k in range(n):
        if k > first:
            d = float(dt[k - 1])
            x_pred = x + v * d
            n00 = c00 + 2.0 * d * c01 + d * d * c11 + a2 * d**4 / 4.0
            n01 = c01 + d * c11 + a2 * d**3 / 2.0
            n11 = c11 + a2 * d * d
            pp[k], pv[k] = x_pred, v
            pp00[k], pp01[k], pp11[k] = n00, n01, n11
            x, c00, c01, c11 = x_pred, n00, n01, n11
            if has_meas[k]:
                s = c00 + r[k]
                k0, k1 = c00 / s, c01 / s
                innov = z[k] - x
                x = x + k0 * innov
                v = v + k1 * innov
                c11 = c11 - k1 * c01
                c01 = (1.0 - k0) * c01
                c00 = (1.0 - k0) * c00
        pos[k], vel[k] = x, v
        p00[k], p01[k], p11[k] = c00, c01, c11

    sp, sv = pos.copy(), vel.copy()
    for k in range(n - 2, first - 1, -1):
        d = float(dt[k])
        a00, a01, a11 = pp00[k + 1], pp01[k + 1], pp11[k + 1]
        det = a00 * a11 - a01 * a01
        if det <= 1e-18:
            continue
        i00, i01, i11 = a11 / det, -a01 / det, a00 / det
        f00 = p00[k] + d * p01[k]
        f01 = p01[k]
        f10 = p01[k] + d * p11[k]
        f11 = p11[k]
        c0 = f00 * i00 + f01 * i01
        c1 = f00 * i01 + f01 * i11
        c2 = f10 * i00 + f11 * i01
        c3 = f10 * i01 + f11 * i11
        dp = sp[k + 1] - pp[k + 1]
        dv = sv[k + 1] - pv[k + 1]
        sp[k] = pos[k] + c0 * dp + c1 * dv
        sv[k] = vel[k] + c2 * dp + c3 * dv
    sp[:first] = sp[first]
    return sp


def fit_positions(
    xy: np.ndarray,
    sigma: np.ndarray,
    has_meas: np.ndarray,
    times: np.ndarray,
    accel_sigma: float = ACCEL_SIGMA_MPS2,
    keep_gap_values: bool = False,
) -> np.ndarray:
    n = len(xy)
    if n == 0 or not np.any(has_meas):
        return xy.copy()
    dt = np.maximum(1e-4, np.diff(times))
    meas_idx = np.flatnonzero(has_meas)
    lo, hi = int(meas_idx[0]), int(meas_idx[-1])
    out = xy.copy()
    weights = np.ones((n, 2))
    for _ in range(ROBUST_ITERATIONS):
        fitted = np.zeros((hi - lo + 1, 2))
        for axis in range(2):
            r = (sigma[lo : hi + 1, axis] ** 2) / np.maximum(weights[lo : hi + 1, axis], 1e-3)
            fitted[:, axis] = _rts_axis(
                xy[lo : hi + 1, axis], r, has_meas[lo : hi + 1], dt[lo:hi], accel_sigma
            )
        resid = np.abs(xy[lo : hi + 1] - fitted) / sigma[lo : hi + 1]
        w = np.where(resid <= HUBER_K, 1.0, HUBER_K / np.maximum(resid, 1e-9))
        weights[lo : hi + 1] = np.where(has_meas[lo : hi + 1, None], w, 1.0)
    out[lo : hi + 1] = fitted
    out[:lo] = out[lo]
    out[hi + 1 :] = out[hi]
    if keep_gap_values:
        _carry_gap_values(out, xy, has_meas, lo, hi)
    else:
        _chord_long_gaps(out, has_meas, times, lo, hi)
    return out


def _carry_gap_values(out: np.ndarray, xy: np.ndarray, has_meas: np.ndarray, lo: int, hi: int) -> None:
    meas = np.flatnonzero(has_meas[lo : hi + 1]) + lo
    shift = out[meas] - xy[meas]
    gaps = np.flatnonzero(~has_meas[lo : hi + 1]) + lo
    for axis in range(2):
        out[gaps, axis] = xy[gaps, axis] + np.interp(gaps, meas, shift[:, axis])


def _chord_long_gaps(out: np.ndarray, has_meas: np.ndarray, times: np.ndarray, lo: int, hi: int) -> None:
    meas = np.flatnonzero(has_meas[lo : hi + 1]) + lo
    for a, b in zip(meas[:-1], meas[1:]):
        if b - a - 1 <= MODEL_GAP_FRAMES:
            continue
        alpha = (times[a + 1 : b] - times[a]) / (times[b] - times[a])
        out[a + 1 : b] = out[a] + alpha[:, None] * (out[b] - out[a])


def fit_member_positions(
    frames_list: list[dict],
    frame_times: list[float],
    active_start: int,
    active_end: int,
    matrix: np.ndarray,
    accel_sigma: float = ACCEL_SIGMA_MPS2,
) -> float:
    idx = range(active_start, active_end + 1)
    times = np.array([frame_times[i] for i in idx], dtype=np.float64)
    xy = np.array([[frames_list[i]["x"], frames_list[i]["y"]] for i in idx], dtype=np.float64)
    has_meas = np.array(
        [bool(frames_list[i].get("_observed", False)) and not frames_list[i].get("occluded", False) for i in idx]
    )
    sigma = np.ones((len(times), 2))
    for k, i in enumerate(idx):
        if has_meas[k]:
            f = frames_list[i]
            sigma[k] = measurement_sigma_m(
                f["foot_uv"], float(f.get("lift_px", 0.0)), bool(f.get("partial", False)), matrix
            )
    fitted = fit_positions(xy, sigma, has_meas, times, accel_sigma, keep_gap_values=True)
    shift = 0.0
    for k, i in enumerate(idx):
        f = frames_list[i]
        if has_meas[k]:
            shift = max(shift, float(np.hypot(fitted[k, 0] - xy[k, 0], fitted[k, 1] - xy[k, 1])))
        f["x"] = round(float(fitted[k, 0]), 3)
        f["y"] = round(float(fitted[k, 1]), 3)
    return shift
