from __future__ import annotations

import numpy as np

COCO_BODY = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
H36M_BODY = [11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
CENTER = (960.0, 540.0)
KEYS = ["x", "distance", "height", "pitch", "yaw", "focal_px"]
STARTS = [(5.0, 1300.0), (8.0, 1800.0), (3.0, 1000.0)]


def project(camera: dict, points: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(points, float).reshape(-1, 3).T
    dx, dy, dz = x - camera["x"], y + camera["distance"], z - camera["height"]
    side = dx * np.cos(camera["yaw"]) - dy * np.sin(camera["yaw"])
    ahead = dx * np.sin(camera["yaw"]) + dy * np.cos(camera["yaw"])
    depth = ahead * np.cos(camera["pitch"]) - dz * np.sin(camera["pitch"])
    up = ahead * np.sin(camera["pitch"]) + dz * np.cos(camera["pitch"])
    return np.stack([CENTER[0] + camera["focal_px"] * side / depth, CENTER[1] - camera["focal_px"] * up / depth], 1)


def fit_camera(points: np.ndarray, pixels: np.ndarray) -> tuple[dict, float]:
    from scipy.optimize import least_squares

    as_camera = lambda p: dict(zip(KEYS, [*p[:5], p[5] * 1000]))
    miss = lambda p: (project(as_camera(p), points) - pixels).ravel()
    fits = [least_squares(miss, [0, distance, 1.5, 0.05, 0, focal / 1000], loss="soft_l1", f_scale=10) for distance, focal in STARTS]
    camera = as_camera(min(fits, key=lambda r: r.cost).x)
    error = np.linalg.norm(project(camera, points) - pixels, axis=1)
    return {k: round(float(v), 4) for k, v in camera.items()}, float(np.median(error))
