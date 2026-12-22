from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

HUBER_ROUNDS = 4
REDESCENDING_ROUNDS = 6


def penalized_path(target: np.ndarray, weight: np.ndarray, acceleration: np.ndarray | float,
                   velocity: np.ndarray | float = 0.0, prior: np.ndarray | None = None,
                   prior_weight: np.ndarray | float = 1e-6) -> np.ndarray:
    n = len(target)
    prior = np.zeros(n) if prior is None else prior
    prior_weight = np.broadcast_to(np.asarray(prior_weight, float), n)
    if n < 4:
        total = weight + prior_weight
        return (weight * target + prior_weight * prior) / np.maximum(total, 1e-12)
    bend = np.broadcast_to(np.asarray(acceleration, float), n)[1:-1]
    bands = np.zeros((3, n))
    bands[2] = weight + prior_weight
    for offset, coefficient in enumerate((1.0, -2.0, 1.0)):
        bands[2, offset:n - 2 + offset] += bend * coefficient ** 2
    bands[1, 1:n - 1] += -2.0 * bend
    bands[1, 2:n] += -2.0 * bend
    bands[0, 2:n] += bend
    pull = np.broadcast_to(np.asarray(velocity, float), n - 1)
    bands[2, :-1] += pull
    bands[2, 1:] += pull
    bands[1, 1:] -= pull
    return solveh_banded(bands, weight * target + prior_weight * prior)


def robust_path(target: np.ndarray, weight: np.ndarray, scale: np.ndarray | float, **penalty) -> tuple[np.ndarray, np.ndarray]:
    trust = np.ones(len(target))
    path = penalized_path(target, weight, **penalty)
    for step in range(HUBER_ROUNDS + REDESCENDING_ROUNDS):
        error = np.abs(target - path) / scale
        trust = np.minimum(1.0, 1.0 / np.maximum(error, 1e-9)) if step < HUBER_ROUNDS else 1.0 / (1.0 + error ** 2) ** 2
        path = penalized_path(target, weight * trust, **penalty)
    return path, trust * (weight > 0)
