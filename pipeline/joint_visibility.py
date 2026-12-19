from __future__ import annotations

import numpy as np

from track_features import compute_foot_uv, compute_heading

HIDDEN_CONF = 0.05
LIMB_RADIUS_OF_HEIGHT = 0.05
TORSO = (5, 6, 12, 11)
LIMBS = ((0, 5), (0, 6), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
FRONT_MARGIN_PX = 6.0


def _inside_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = points[:, 0:1], points[:, 1:2]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    crosses = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-9, y2 - y1) + x1)
    return crosses.sum(axis=1) % 2 == 1


def _near_segments(points: np.ndarray, kpts: np.ndarray, radius: float) -> np.ndarray:
    hit = np.zeros(len(points), dtype=bool)
    for a, b in LIMBS:
        p, q = kpts[a, :2], kpts[b, :2]
        d = q - p
        t = np.clip(((points - p) @ d) / max(float(d @ d), 1e-9), 0.0, 1.0)
        hit |= np.linalg.norm(points - (p + t[:, None] * d), axis=1) <= radius
    return hit


def body_mask(points: np.ndarray, det: dict) -> np.ndarray:
    kpts = np.array(det["keypoints"], dtype=np.float64)
    height = det["bbox"][3] - det["bbox"][1]
    return _inside_polygon(points, kpts[list(TORSO), :2]) | _near_segments(points, kpts, LIMB_RADIUS_OF_HEIGHT * height)


def mark_hidden_joints(dets: list[dict]) -> int:
    hidden = 0
    foot_v = [float(d["foot_uv"][1]) for d in dets]
    for i, det in enumerate(dets):
        kpts = np.array(det["keypoints"], dtype=np.float64)
        points = kpts[:, :2]
        covered = np.zeros(len(points), dtype=bool)
        for j, other in enumerate(dets):
            if j != i and foot_v[j] > foot_v[i] + FRONT_MARGIN_PX:
                covered |= body_mask(points, other)
        covered &= kpts[:, 2] > HIDDEN_CONF
        if covered.any():
            kpts[covered, 2] = HIDDEN_CONF
            hidden += int(covered.sum())
            det["keypoints"] = [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in kpts]
            fu, fv = compute_foot_uv(det["keypoints"], tuple(det["bbox"]))
            det["foot_uv"] = [round(fu, 1), round(fv, 1)]
            det["heading"] = compute_heading(det["keypoints"])
    return hidden
