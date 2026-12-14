from __future__ import annotations

import numpy as np

from .pose_lift import flip_h36m

from .kinematic_fit import _rts_axis, fit_positions

OBSERVED_SIGMA_M = 0.08
KALMAN_ACCEL_SIGMA = 3.0
FORMATION_NEIGHBOURS = 4
CONTEXT_FRAMES = 8
VELOCITY_FRAMES = 5
HYBRID_SWITCH_FRAMES = 150
SPEED_LIMIT_MPS = 4.2
UNISON_CONTEXT = 60
UNISON_MIN_CONTEXT = 20
UNISON_TOP_K = 3
UNISON_TEMPERATURE = 0.08


def _span(hidden: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(hidden)
    return int(idx[0]), int(idx[-1])


def linear_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    out = xy.copy()
    seen = ~hidden
    for axis in range(2):
        out[hidden, axis] = np.interp(times[hidden], times[seen], xy[seen, axis])
    return out


def baseline_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    filled = linear_xy(times, xy, hidden, neighbours)
    sigma = np.where(hidden, 1.0, OBSERVED_SIGMA_M)[:, None] * np.ones((1, 2))
    return fit_positions(filled, sigma, ~hidden, times)


def kalman_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    dt = np.maximum(1e-4, np.diff(times))
    r = np.where(hidden, 1e6, OBSERVED_SIGMA_M**2)
    out = xy.copy()
    for axis in range(2):
        out[:, axis] = _rts_axis(xy[:, axis], r, ~hidden, dt, KALMAN_ACCEL_SIGMA)
    a, b = _span(hidden)
    gap_times = times[a : b + 1]
    alpha = ((gap_times - times[a - 1]) / (times[b + 1] - times[a - 1]))[:, None]
    residual_a, residual_b = xy[a - 1] - out[a - 1], xy[b + 1] - out[b + 1]
    out[a : b + 1] += (1.0 - alpha) * residual_a + alpha * residual_b
    out[~hidden] = xy[~hidden]
    return out


def _nearest_neighbours(xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray, k: int) -> np.ndarray:
    a, b = _span(hidden)
    complete = np.flatnonzero(~np.isnan(neighbours[:, a : b + 1]).any(axis=(1, 2)))
    if len(complete) == 0:
        return complete
    ref = 0.5 * (xy[max(a - 1, 0)] + xy[min(b + 1, len(xy) - 1)])
    dist = np.hypot(*(neighbours[complete, max(a - 1, 0)] - ref).T)
    return complete[np.argsort(dist)[:k]]


def formation_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    chosen = _nearest_neighbours(xy, hidden, neighbours, FORMATION_NEIGHBOURS)
    if len(chosen) < 2:
        return kalman_xy(times, xy, hidden, neighbours)
    anchor = np.nanmean(neighbours[chosen], axis=0)
    offset = xy - anchor
    offset_filled = linear_xy(times, offset, hidden, neighbours)
    out = xy.copy()
    out[hidden] = (anchor + offset_filled)[hidden]
    return out


def hermite_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    a, b = _span(hidden)
    ta, tb = times[a - 1], times[b + 1]
    span = tb - ta
    va = (xy[a - 1] - xy[a - 1 - VELOCITY_FRAMES]) / (ta - times[a - 1 - VELOCITY_FRAMES])
    vb = (xy[b + 1 + VELOCITY_FRAMES] - xy[b + 1]) / (times[b + 1 + VELOCITY_FRAMES] - tb)
    s = ((times[hidden] - ta) / span)[:, None]
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    out = xy.copy()
    out[hidden] = h00 * xy[a - 1] + h10 * span * va + h01 * xy[b + 1] + h11 * span * vb
    return out


def hybrid_xy(times: np.ndarray, xy: np.ndarray, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    a, b = _span(hidden)
    short = hidden.sum() <= HYBRID_SWITCH_FRAMES
    has_context = a - 1 - VELOCITY_FRAMES >= 0 and b + 1 + VELOCITY_FRAMES < len(xy) and not hidden[a - 1 - VELOCITY_FRAMES : a].any() and not hidden[b + 1 : b + 2 + VELOCITY_FRAMES].any()
    if short and has_context:
        return hermite_xy(times, xy, hidden, neighbours)
    if short:
        return linear_xy(times, xy, hidden, neighbours)
    return kalman_xy(times, xy, hidden, neighbours)


def _max_speed(times: np.ndarray, xy: np.ndarray) -> float:
    return float((np.hypot(*np.diff(xy, axis=0).T) / np.maximum(1e-4, np.diff(times))).max())


def fill_gaps_xy(times: np.ndarray, xy: np.ndarray, observed: np.ndarray) -> np.ndarray:
    out = xy.copy()
    idx = np.flatnonzero(observed)
    for ia, ib in zip(idx[:-1], idx[1:]):
        if ib - ia <= 1:
            continue
        lo, hi = ia, ib
        while lo > 0 and ia - lo < VELOCITY_FRAMES and observed[lo - 1]:
            lo -= 1
        while hi < len(xy) - 1 and hi - ib < VELOCITY_FRAMES and observed[hi + 1]:
            hi += 1
        hidden = np.zeros(hi - lo + 1, dtype=bool)
        hidden[ia - lo + 1 : ib - lo] = True
        window_times, window_xy = times[lo : hi + 1], xy[lo : hi + 1]
        no_neighbours = np.empty((0, len(hidden), 2))
        path = hybrid_xy(window_times, window_xy, hidden, no_neighbours)
        if _max_speed(window_times, path) > SPEED_LIMIT_MPS:
            path = linear_xy(window_times, window_xy, hidden, no_neighbours)
        out[ia + 1 : ib] = path[hidden]
    return out


XY_ESTIMATORS = {
    "baseline_linear_plus_fit": baseline_xy,
    "linear": linear_xy,
    "kalman_cv": kalman_xy,
    "formation_relative": formation_xy,
    "hermite": hermite_xy,
    "hybrid_hermite_then_kalman": hybrid_xy,
}


def pose_linear(poses: np.ndarray, hidden: np.ndarray, library: np.ndarray, library_ok: np.ndarray, others: np.ndarray) -> np.ndarray:
    a, b = _span(hidden)
    n = b - a + 1
    alpha = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    return (1.0 - alpha) * poses[a - 1] + alpha * poses[b + 1]


def _retrieval_cost(library: np.ndarray, ok: np.ndarray, pre: np.ndarray, post: np.ndarray, length: int) -> np.ndarray:
    n, c = len(library), len(pre)
    cost = np.full(n, np.inf)
    lo, hi = c, n - length - c
    if hi <= lo:
        return cost
    taus = np.arange(lo, hi)
    total = np.zeros(len(taus))
    valid = np.ones(len(taus), dtype=bool)
    for j in range(1, c + 1):
        before = library[taus - j]
        after = library[taus + length + j - 1]
        total += np.linalg.norm((before - pre[c - j]).reshape(len(taus), -1), axis=1)
        total += np.linalg.norm((after - post[j - 1]).reshape(len(taus), -1), axis=1)
        valid &= ok[taus - j] & ok[taus + length + j - 1]
    segment_ok = np.add.accumulate(~ok)
    seg_bad = segment_ok[taus + length - 1] - segment_ok[taus - 1]
    cost[taus] = np.where(valid & (seg_bad == 0), total, np.inf)
    return cost


def pose_retrieval(poses: np.ndarray, hidden: np.ndarray, library: np.ndarray, library_ok: np.ndarray, others: np.ndarray) -> np.ndarray:
    a, b = _span(hidden)
    length = b - a + 1
    pre = poses[a - CONTEXT_FRAMES : a]
    post = poses[b + 1 : b + 1 + CONTEXT_FRAMES]
    ok = library_ok.copy()
    ok[max(0, a - length - 2 * CONTEXT_FRAMES) : min(len(ok), b + length + 2 * CONTEXT_FRAMES)] = False
    cost = _retrieval_cost(library, ok, pre, post, length)
    if not np.isfinite(cost).any():
        return pose_linear(poses, hidden, library, library_ok, others)
    tau = int(np.argmin(cost))
    segment = library[tau : tau + length].copy()
    start_delta = poses[a - 1] - library[tau - 1]
    end_delta = poses[b + 1] - library[tau + length]
    alpha = (np.arange(1, length + 1) / (length + 1))[:, None, None]
    return segment + (1.0 - alpha) * start_delta + alpha * end_delta


def blend_poses(pose_a: np.ndarray, pose_b: np.ndarray, count: int) -> np.ndarray:
    alpha = (np.arange(1, count + 1) / (count + 1))[:, None, None]
    return (1.0 - alpha) * pose_a + alpha * pose_b


def _context_distance(own: np.ndarray, cand: np.ndarray) -> float:
    ok = ~np.isnan(own).any(axis=(1, 2)) & ~np.isnan(cand).any(axis=(1, 2))
    if ok.sum() < UNISON_MIN_CONTEXT:
        return np.inf
    return float(np.linalg.norm(own[ok] - cand[ok], axis=-1).mean())


def pose_unison(poses: np.ndarray, hidden: np.ndarray, library: np.ndarray, library_ok: np.ndarray, others: np.ndarray) -> np.ndarray:
    a, b = _span(hidden)
    length = b - a + 1
    context = np.r_[np.arange(max(0, a - UNISON_CONTEXT), a), np.arange(b + 1, min(len(poses), b + 1 + UNISON_CONTEXT))]
    candidates = []
    for track in others:
        for variant in (track, flip_h36m(np.nan_to_num(track)) + np.where(np.isnan(track), np.nan, 0.0)):
            candidates.append((_context_distance(poses[context], variant[context]), variant))
    candidates = sorted((c for c in candidates if np.isfinite(c[0])), key=lambda c: c[0])
    usable = [(d, v) for d, v in candidates if not np.isnan(v[a : b + 1]).any()][:UNISON_TOP_K]
    if not usable:
        return pose_linear(poses, hidden, library, library_ok, others)
    weights = np.array([np.exp(-d / UNISON_TEMPERATURE) for d, _ in usable])
    consensus = sum(w * v[a : b + 1] for w, (_, v) in zip(weights, usable)) / weights.sum()
    start_delta = poses[a - 1] - sum(w * v[a - 1] for w, (_, v) in zip(weights, usable) if not np.isnan(v[a - 1]).any()) / max(1e-9, sum(w for w, (_, v) in zip(weights, usable) if not np.isnan(v[a - 1]).any()))
    end_delta = poses[b + 1] - sum(w * v[b + 1] for w, (_, v) in zip(weights, usable) if not np.isnan(v[b + 1]).any()) / max(1e-9, sum(w for w, (_, v) in zip(weights, usable) if not np.isnan(v[b + 1]).any()))
    alpha = (np.arange(1, length + 1) / (length + 1))[:, None, None]
    return consensus + (1.0 - alpha) * start_delta + alpha * end_delta


POSE_ESTIMATORS = {
    "linear_blend": pose_linear,
    "unison_transfer": pose_unison,
    "motion_retrieval": pose_retrieval,
}
