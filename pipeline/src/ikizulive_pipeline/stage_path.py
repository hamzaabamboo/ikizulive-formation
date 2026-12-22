from __future__ import annotations

import numpy as np

from .robust_path import robust_path

ACCELERATION_X = 4.0
ACCELERATION_Y = 4.0
OUTLIER_SIGMAS = 3.0
MIN_NOISE_M = 0.04
VELOCITY_PENALTY = 0.4
MAX_NOISE_M = 2.0
FOOT_NOISE_PX = {"both": 7.0, "mesh": 11.0, "single": 15.0, "box": 40.0}


def foot_observation(points: np.ndarray, conf: np.ndarray, mesh: np.ndarray | None, foot_uv: list[float]) -> tuple[np.ndarray, float]:
    left, right = conf[15] >= 0.3, conf[16] >= 0.3
    if left and right:
        return points[15:17].mean(0), FOOT_NOISE_PX["both"]
    if mesh is not None and np.abs(mesh[15:17]).sum() > 0:
        return mesh[15:17].mean(0), FOOT_NOISE_PX["mesh"]
    if left or right:
        return points[15 if left else 16], FOOT_NOISE_PX["single"]
    return np.asarray(foot_uv, float), FOOT_NOISE_PX["box"]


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
    for axis, acceleration in enumerate((ACCELERATION_X, ACCELERATION_Y)):
        sigma = np.where(seen, noise[:, axis], 1.0)
        reference = float(np.median(sigma[visible]))
        weight = np.where(seen, (reference / sigma) ** 2, 0.0)
        out[:, axis], _ = robust_path(
            np.where(seen, observed[:, axis], 0.0), weight, OUTLIER_SIGMAS * sigma,
            acceleration=(reference / acceleration) ** 2 * fps ** 4, velocity=VELOCITY_PENALTY * reference ** 2 * fps ** 2 / 4,
            prior=prior[:, axis], prior_weight=np.where(visible, 1e-6, (reference / hidden_noise) ** 2),
        )
    return out
