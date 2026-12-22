from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .robust_path import penalized_path, robust_path

COCO_FROM_H36M = {5: 11, 6: 14, 7: 12, 8: 15, 9: 13, 10: 16, 11: 4, 12: 1, 13: 5, 14: 2, 15: 6, 16: 3}
FACE_OFFSETS = {0: (0.0, 0.0), 1: (0.035, 0.035), 2: (-0.035, 0.035), 3: (0.075, 0.02), 4: (-0.075, 0.02)}
SEEN_CONF = 0.3
MESH_CONF = 0.45
INFERRED_CONF = 0.35
MESH_WEIGHT = 0.3
JOINT_NOISE_M = 0.022
OUTLIER_M = 0.16
JOLT_M = 0.28
FPS_REFERENCE = 30.0
JOINT_ACCELERATION = {**{j: 14.0 for j in (0, 1, 2, 3, 4, 5, 6, 11, 12)}, 7: 30.0, 8: 30.0, 9: 45.0, 10: 45.0,
                      13: 28.0, 14: 28.0, 15: 38.0, 16: 38.0}
RESIDUAL_DECAY = 0.004
RESIDUAL_VELOCITY = 0.03
HIDDEN_BEND_FRAMES = 4.0
SCALE_BEND_FRAMES = 20.0
SIDE_GROUPS = (((5, 6), (7, 8), (9, 10)), ((11, 12), (13, 14), (15, 16)))
SWAP_COST = 0.012


def bend_penalty(noise: float, acceleration: float, fps: float) -> float:
    return (noise / acceleration) ** 2 * fps ** 4


def pose_offsets(pose: np.ndarray) -> np.ndarray:
    offsets = np.empty((len(pose), 17, 2))
    pelvis = pose[:, 0, :2]
    for joint, source in COCO_FROM_H36M.items():
        offsets[:, joint] = pose[:, source, :2] - pelvis
    across = pose[:, 11, :2] - pose[:, 14, :2]
    width = np.clip(np.linalg.norm(pose[:, 11] - pose[:, 14], axis=1, keepdims=True), 0.15, None)
    turn = across / width
    up = pose[:, 10, :2] - pose[:, 8, :2]
    up = up / np.clip(np.linalg.norm(pose[:, 10] - pose[:, 8], axis=1, keepdims=True), 0.1, None)
    face = 0.45 * pose[:, 9, :2] + 0.55 * pose[:, 10, :2] - pelvis
    for joint, (side, rise) in FACE_OFFSETS.items():
        offsets[:, joint] = face + side * turn + rise * up
    return offsets * [1, -1]


def body_scale(points: np.ndarray, conf: np.ndarray, offsets: np.ndarray, fallback: np.ndarray, fps: float) -> np.ndarray:
    use = np.zeros(17, bool)
    use[[5, 6, 11, 12, 13, 14, 15, 16]] = True
    weight = np.where((conf >= 0.5) & use, conf, 0.0)
    total = weight.sum(1, keepdims=True)
    safe = np.maximum(total, 1e-6)[:, :, None]
    p = points - (points * weight[:, :, None]).sum(1, keepdims=True) / safe
    o = offsets - (offsets * weight[:, :, None]).sum(1, keepdims=True) / safe
    numerator = (p * o * weight[:, :, None]).sum((1, 2))
    denominator = (o * o * weight[:, :, None]).sum((1, 2))
    ratio = numerator / np.maximum(denominator, 1e-6)
    measurable = (total[:, 0] > 3) & (denominator > 0.15) & (ratio > 0.4 * fallback) & (ratio < 2.5 * fallback)
    if measurable.any():
        fallback = fallback * np.median((ratio / fallback)[measurable])
    good = measurable & (ratio > 0.6 * fallback) & (ratio < 1.6 * fallback)
    target = np.where(good, np.log(np.maximum(ratio, 1.0) / fallback), 0.0)
    bend = bend_penalty(0.05, 0.6, fps)
    path, _ = robust_path(target, good * 1.0, 0.12, acceleration=bend, velocity=bend / SCALE_BEND_FRAMES ** 2, prior_weight=0.01)
    return fallback * np.exp(path)


def unswap_sides(points: np.ndarray, conf: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points, conf = points.copy(), conf.copy()
    for pairs in SIDE_GROUPS:
        left, right = [p[0] for p in pairs], [p[1] for p in pairs]
        order = (left + right, right + left)
        cost, back = np.array([0.0, SWAP_COST]), np.zeros((len(points), 2), int)
        for i in range(1, len(points)):
            step = np.zeros((2, 2))
            for now in (0, 1):
                for then in (0, 1):
                    a, b = order[now], order[then]
                    weight = np.minimum(conf[i, a], conf[i - 1, b])
                    weight = np.where(weight >= SEEN_CONF, weight, 0.0)
                    if weight.sum() > 0.5:
                        distance = np.linalg.norm(points[i, a] - points[i - 1, b], axis=1) / size[i]
                        step[now, then] = float((np.minimum(distance, 0.6) * weight).sum() / weight.sum())
                    elif now != then:
                        step[now, then] = 0.02
            total = cost[None, :] + step
            back[i] = total.argmin(1)
            cost = total.min(1) + [0.0, SWAP_COST]
        state = np.empty(len(points), int)
        state[-1] = int(cost.argmin())
        for i in range(len(points) - 1, 0, -1):
            state[i - 1] = back[i, state[i]]
        swapped = np.flatnonzero(state)
        for a, b in pairs:
            points[swapped, a], points[swapped, b] = points[swapped, b], points[swapped, a].copy()
            conf[swapped, a], conf[swapped, b] = conf[swapped, b], conf[swapped, a].copy()
    return points, conf


def complete_body(points: np.ndarray, conf: np.ndarray, mesh: np.ndarray, mesh_ok: np.ndarray, pose: np.ndarray,
                  fallback_scale: np.ndarray, root_prior: np.ndarray, fps: float,
                  torso: np.ndarray | None = None, torso_weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, conf = unswap_sides(points, conf, fallback_scale)
    offsets = gaussian_filter1d(median_filter(pose_offsets(pose), size=(5, 1, 1), mode="nearest"), 1.0, axis=0)
    scale = body_scale(points, conf, offsets, fallback_scale, fps)
    placed = offsets * scale[:, None, None]
    seen = conf >= SEEN_CONF
    weight = np.where(seen, np.clip(conf, 0, 1) ** 2, 0.0)
    target = np.where(seen[:, :, None], points, 0.0)
    from_mesh = ~seen & mesh_ok[:, None] & (np.abs(mesh).sum(2) > 0)
    target = np.where(from_mesh[:, :, None], mesh, target)
    weight = np.where(from_mesh, MESH_WEIGHT, weight)

    hips = weight[:, [11, 12]]
    shoulders = weight[:, [5, 6]]
    guess = target - placed
    core = np.concatenate([hips * 2, shoulders], 1)
    core_guess = guess[:, [11, 12, 5, 6]]
    root_weight = core.sum(1)
    root_target = (core_guess * core[:, :, None]).sum(1) / np.maximum(root_weight, 1e-6)[:, None]
    if torso is not None:
        found = torso_weight > 0
        root_target[found] = torso[found] - placed[found][:, [5, 6, 11, 12]].mean(1)
        root_weight = np.where(found, torso_weight, root_weight)
    known = root_weight > 0
    gap = ~(known[1:] & known[:-1])
    bend = bend_penalty(JOINT_NOISE_M, 12.0, fps)
    median = float(np.median(scale))
    root = np.empty_like(root_target)
    for axis in range(2):
        offset, _ = robust_path(
            np.where(root_weight > 0, root_target[:, axis] - root_prior[:, axis], 0.0), np.minimum(root_weight, 2.0),
            OUTLIER_M * median * 1.5, acceleration=bend,
            velocity=np.where(gap, bend / HIDDEN_BEND_FRAMES ** 2, RESIDUAL_VELOCITY), prior_weight=np.where(known, RESIDUAL_DECAY, 1e-6),
        )
        root[:, axis] = root_prior[:, axis] + offset

    result = np.empty_like(points)
    state = np.full(conf.shape, INFERRED_CONF)
    for joint in range(17):
        trust = np.ones(len(points))
        paths = []
        for axis in range(2):
            residual = np.where(weight[:, joint] > 0, (target[:, joint, axis] - root[:, axis] - placed[:, joint, axis]) / scale, 0.0)
            path, kept = robust_path(
                residual, weight[:, joint], OUTLIER_M, acceleration=bend_penalty(JOINT_NOISE_M, JOINT_ACCELERATION[joint], fps),
                velocity=RESIDUAL_VELOCITY, prior_weight=RESIDUAL_DECAY,
            )
            trust = np.minimum(trust, kept)
            paths.append(residual)
        for axis, residual in enumerate(paths):
            path = penalized_path(
                residual, weight[:, joint] * trust, bend_penalty(JOINT_NOISE_M, JOINT_ACCELERATION[joint], fps),
                RESIDUAL_VELOCITY, prior_weight=RESIDUAL_DECAY,
            )
            result[:, joint, axis] = root[:, axis] + placed[:, joint, axis] + path * scale
            jolt = np.r_[0.0, np.abs(np.diff(result[:, joint, axis]))] / scale
            if (jolt > JOLT_M).any():
                settle = np.where(gaussian_filter1d((jolt > JOLT_M).astype(float), 2.0) > 0.02, 0.05, 1.0)
                result[:, joint, axis] = penalized_path(result[:, joint, axis], settle, 0.15)
        good = trust > 0.25
        state[:, joint] = np.where(good & seen[:, joint], np.maximum(conf[:, joint], 0.5), np.where(good & from_mesh[:, joint], MESH_CONF, INFERRED_CONF))
    return result, state, scale
