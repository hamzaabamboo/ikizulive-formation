from __future__ import annotations

import numpy as np

from .robust_path import robust_path

ACCELERATION_X = 4.0
ACCELERATION_Y = 4.0
OUTLIER_SIGMAS = 3.0
MIN_NOISE_M = 0.04
VELOCITY_PENALTY = 0.4
MAX_NOISE_M = 2.0
HIDDEN_BEND_FRAMES = 6.0
FOOT_NOISE_PX = {"both": 7.0, "mesh": 11.0, "single": 15.0, "box": 40.0}


def lower_body(dancer: dict, mesh: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    keypoints = np.asarray(dancer["keypoints"], float)
    points, sure = keypoints[:, :2], keypoints[:, 2] >= 0.3
    fitted = mesh is not None and np.abs(mesh[15:17]).sum() > 0
    hips = points[11:13].mean(0) if sure[11:13].all() else mesh[11:13].mean(0) if fitted else None
    if sure[15:17].all():
        return points[15:17], hips, FOOT_NOISE_PX["both"]
    if fitted:
        return mesh[15:17], hips, FOOT_NOISE_PX["mesh"]
    if sure[15:17].any():
        return np.repeat(points[15:17][sure[15:17]], 2, axis=0), hips, FOOT_NOISE_PX["single"]
    return None, hips, FOOT_NOISE_PX["box"]


def bib_torso(hit: list, scale: float) -> tuple[np.ndarray, np.ndarray]:
    _, x, y, x1, _, x2, _, area, _ = hit
    unseen = 1.0 - min(1.0, area)
    return np.array([(x + (x1 + x2) / 2) / 2, y]), scale * np.array([0.05 + 0.25 * unseen, 0.08 + 0.3 * unseen])


def stage_noise(to_stage: np.ndarray, uv: np.ndarray, noise: np.ndarray) -> np.ndarray:
    def project(points: np.ndarray) -> np.ndarray:
        h = np.c_[points, np.ones(len(points))] @ to_stage.T
        return h[:, :2] / h[:, 2:3]

    base = project(uv)
    across = np.abs(project(uv + [1, 0]) - base) * noise[:, :1]
    down = np.abs(project(uv + [0, 1]) - base) * noise[:, 1:]
    return np.clip(np.hypot(across, down), MIN_NOISE_M, MAX_NOISE_M)


def solve_stage_path(observed: np.ndarray, noise: np.ndarray, seen: np.ndarray, visible: np.ndarray, prior: np.ndarray,
                     fps: float, hidden_noise: float) -> np.ndarray:
    out = np.empty_like(prior)
    gap = ~(seen[1:] & seen[:-1])
    for axis, acceleration in enumerate((ACCELERATION_X, ACCELERATION_Y)):
        sigma = np.where(seen, noise[:, axis], 1.0)
        reference = float(np.median(sigma[visible]))
        weight = np.where(seen, (reference / sigma) ** 2, 0.0)
        bend = (reference / acceleration) ** 2 * fps ** 4
        out[:, axis], _ = robust_path(
            np.where(seen, observed[:, axis], 0.0), weight, OUTLIER_SIGMAS * sigma, acceleration=bend,
            velocity=np.where(gap, bend / HIDDEN_BEND_FRAMES ** 2, VELOCITY_PENALTY * reference ** 2 * fps ** 2 / 4),
            prior=prior[:, axis], prior_weight=np.where(visible, 1e-6, (reference / hidden_noise) ** 2),
        )
    return out
