from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_closing, median_filter

from .occlusion_geometry import Projector

ANKLES = (6, 3)
MAX_AIRTIME_SEC = 0.75
MIN_EVENT_M = 0.035
EVENT_EDGE_M = 0.015
AIRBORNE_M = 0.06
MIN_HIP_SHARE = 0.4
MIN_EVENT_FRAMES = 3
RAISED_M = 0.08
POSE_DEPTH_NOISE_M = 0.08
HIP_NOISE_M = 0.03
GRAVITY = 9.81
AIRTIME_SLACK = 1.3
HEIGHT_SLACK_M = 0.05


def pixels_per_metre(projector: Projector, ground_uv: np.ndarray) -> np.ndarray:
    stage = projector.stage(ground_uv)
    return np.linalg.norm(projector.image(stage + [0.5, 0]) - projector.image(stage - [0.5, 0]), axis=1)


def support_offset(pose: np.ndarray) -> np.ndarray:
    ankles = np.asarray(pose, float)[..., ANKLES, :]
    lift = np.abs(ankles[..., 0, 1] - ankles[..., 1, 1])
    share = np.clip((lift - 0.032) / 0.04, 0, 1)[..., None]
    lower = np.where((ankles[..., 0, 1] < ankles[..., 1, 1])[..., None], ankles[..., 0, :], ankles[..., 1, :])
    point = (1 - share) * ankles.mean(-2) + share * 0.65 * lower
    return np.stack([point[..., 0], -point[..., 2]], axis=-1)


def _fill_dips(values: np.ndarray, size: int) -> np.ndarray:
    padded = np.pad(values, 2 * size, mode="edge")
    return grey_closing(padded, size=size)[2 * size:-2 * size]


def floor_scale(projector: Projector, low_ankle: np.ndarray, known: np.ndarray, fps: float) -> np.ndarray:
    rows = np.flatnonzero(known)
    if not len(rows):
        return np.ones(len(low_ankle))
    feet = median_filter(np.interp(np.arange(len(low_ankle)), rows, low_ankle[rows]), size=9, mode="nearest")
    floor = _fill_dips(feet, round(MAX_AIRTIME_SEC * fps) | 1)
    return pixels_per_metre(projector, np.c_[np.zeros(len(floor)), floor])


def jump_lift(low_ankle: np.ndarray, hip: np.ndarray, scale: np.ndarray, known: np.ndarray, fps: float) -> np.ndarray:
    lift = np.zeros(len(low_ankle))
    index = np.flatnonzero(known)
    if len(index) < 4:
        return lift
    size = round(MAX_AIRTIME_SEC * fps) | 1
    for run in np.split(index, np.flatnonzero(np.diff(index) > 3) + 1):
        if len(run) < 2 * MIN_EVENT_FRAMES:
            continue
        span = np.arange(run[0], run[-1] + 1)
        feet = median_filter(np.interp(span, run, low_ankle[run]), size=3, mode="nearest")
        hips = median_filter(np.interp(span, run, hip[run]), size=3, mode="nearest")
        rise = (_fill_dips(feet, size) - feet) / scale[span]
        body = (_fill_dips(hips, size) - hips) / scale[span]
        edges = np.flatnonzero(np.diff(np.r_[False, rise > EVENT_EDGE_M, False].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            peak = rise[a:b].max()
            if b - a >= MIN_EVENT_FRAMES and peak >= MIN_EVENT_M and body[a:b].max() >= MIN_HIP_SHARE * peak:
                lift[span[a:b]] = rise[a:b]
    return lift


def airborne_height(lift: np.ndarray, fps: float) -> np.ndarray:
    height = np.zeros(len(lift))
    edges = np.flatnonzero(np.diff(np.r_[False, lift > 0, False].astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        peak = lift[a:b].max()
        if peak >= AIRBORNE_M:
            possible = AIRTIME_SLACK * GRAVITY * ((b - a) / fps) ** 2 / 8 + HEIGHT_SLACK_M
            height[a:b] = lift[a:b] * min(1.0, possible / peak)
    return height


def hip_ground(projector: Projector, ankles: np.ndarray, hip_u: np.ndarray, lift: np.ndarray, pose: np.ndarray, scale: np.ndarray) -> np.ndarray:
    feet = pose[:, ANKLES]
    raised = feet[:, :, 1] - feet[:, :, 1].min(1, keepdims=True)
    weight = 1.0 / (1.0 + (raised / RAISED_M) ** 2)
    depth = np.empty((len(pose), 2))
    for side in (0, 1):
        ground = ankles[:, side] + np.c_[np.zeros(len(pose)), scale * (raised[:, side] + lift)]
        depth[:, side] = projector.stage(ground)[:, 1] + feet[:, side, 2]
    y = (depth * weight).sum(1) / weight.sum(1)
    return np.c_[across_stage(projector, hip_u, y), y]


def across_stage(projector: Projector, u: np.ndarray, y: np.ndarray) -> np.ndarray:
    left = projector.image(np.c_[np.full(len(y), -0.5), y])[:, 0]
    right = projector.image(np.c_[np.full(len(y), 0.5), y])[:, 0]
    return (u - (left + right) / 2) / (right - left)


def shared_jump(heights: np.ndarray, seen: np.ndarray, share: float = 0.6, least: int = 3) -> np.ndarray:
    up = (heights > 0) & seen
    together = (seen.sum(0) >= least) & (up.sum(0) >= share * np.maximum(seen.sum(0), 1))
    middle = np.zeros(heights.shape[1])
    for i in np.flatnonzero(together):
        middle[i] = np.median(heights[up[:, i], i])
    return middle
