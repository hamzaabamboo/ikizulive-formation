from __future__ import annotations

import math

import numpy as np

JOINTS = 17
BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
)
SYMMETRIC_BONES: tuple[tuple[int, int], ...] = (
    (0, 3), (1, 4), (2, 5), (10, 13), (11, 14), (12, 15),
)
KEYPOINT_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
MIRROR_JOINT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16),
)
KNEES = (((1, 2), (2, 3)), ((4, 5), (5, 6)))
ELBOWS = (((11, 12), (12, 13)), ((14, 15), (15, 16)))
BONE_INDEX = {bone: i for i, bone in enumerate(BONES)}
MAX_FLEXION = math.radians(145.0)
MAX_HYPEREXTENSION_SIN = math.sin(math.radians(2.0))
RELIABLE_LENGTH_RATIO = 0.45
SMOOTH_SIGMA = 1.5
LR_SWAP_RATIO = 0.7
LR_SWAP_MIN_COST = 0.12
LR_LOOKBACK = 12


def mirror_permutation() -> list[int]:
    perm = list(range(JOINTS))
    for left, right in MIRROR_JOINT_PAIRS:
        perm[left], perm[right] = right, left
    return perm


def gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(values) < 3:
        return values.copy()
    radius = max(1, int(math.ceil(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    flat = values.reshape(len(values), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    return out.reshape(values.shape)


def unit(vectors: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norm, 1e-9)


def fill_series(series: np.ndarray, valid: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    out = np.empty_like(series)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        out[:] = fallback
        return out
    t = np.arange(len(series))
    flat = series.reshape(len(series), -1)
    res = np.empty_like(flat)
    for c in range(flat.shape[1]):
        res[:, c] = np.interp(t, idx, flat[idx, c])
    return res.reshape(series.shape)


def correct_lr_swaps(poses: np.ndarray) -> tuple[np.ndarray, int]:
    perm = mirror_permutation()
    out = poses.copy()
    last_index = -10**9
    last_pose: np.ndarray | None = None
    swaps = 0
    for t in range(len(out)):
        pose = out[t]
        if np.isnan(pose[0, 0]):
            continue
        if last_pose is not None and t - last_index <= LR_LOOKBACK:
            keep = float(np.linalg.norm(pose - last_pose, axis=-1).mean())
            swap = float(np.linalg.norm(pose[perm] - last_pose, axis=-1).mean())
            if keep > LR_SWAP_MIN_COST and swap < LR_SWAP_RATIO * keep:
                out[t] = pose[perm]
                swaps += 1
        last_pose = out[t]
        last_index = t
    return out, swaps


def bone_lengths(poses: np.ndarray) -> np.ndarray:
    observed = ~np.isnan(poses[:, 0, 0])
    lengths = np.array(
        [
            np.median(np.linalg.norm(poses[observed, c] - poses[observed, p], axis=-1))
            for p, c in BONES
        ]
    )
    for a, b in SYMMETRIC_BONES:
        lengths[a] = lengths[b] = 0.5 * (lengths[a] + lengths[b])
    return lengths


def torso_frame(directions: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spine = directions[:, BONE_INDEX[(0, 7)]] * lengths[BONE_INDEX[(0, 7)]] + (
        directions[:, BONE_INDEX[(7, 8)]] * lengths[BONE_INDEX[(7, 8)]]
    )
    span = directions[:, BONE_INDEX[(8, 11)]] * lengths[BONE_INDEX[(8, 11)]] - (
        directions[:, BONE_INDEX[(8, 14)]] * lengths[BONE_INDEX[(8, 14)]]
    )
    up = unit(spine)
    forward = unit(np.cross(span, up))
    return up, forward


def clamp_hinges(directions: np.ndarray, forward: np.ndarray) -> np.ndarray:
    out = directions.copy()
    cos_max = math.cos(MAX_FLEXION)
    sin_max = math.sin(MAX_FLEXION)
    for hinge_set, forward_only in ((KNEES, True), (ELBOWS, False)):
        for upper_bone, lower_bone in hinge_set:
            lower = BONE_INDEX[lower_bone]
            t = out[:, BONE_INDEX[upper_bone]]
            s = out[:, lower]
            if forward_only:
                plane_forward = forward - np.sum(forward * t, axis=-1, keepdims=True) * t
                plane_forward = unit(plane_forward)
                ahead = np.sum(s * plane_forward, axis=-1, keepdims=True)
                tangent = s - ahead * plane_forward
                tangent = np.where(np.linalg.norm(tangent, axis=-1, keepdims=True) < 1e-6, t, unit(tangent))
                limited = tangent * math.sqrt(1 - MAX_HYPEREXTENSION_SIN**2) + MAX_HYPEREXTENSION_SIN * plane_forward
                s = np.where(ahead > MAX_HYPEREXTENSION_SIN, limited, s)
            cos_angle = np.sum(s * t, axis=-1, keepdims=True)
            too_bent = cos_angle < cos_max
            perp = unit(s - cos_angle * t)
            if forward_only:
                bends_forward = np.sum(perp * plane_forward, axis=-1, keepdims=True) > MAX_HYPEREXTENSION_SIN
                perp = np.where(bends_forward, -plane_forward, perp)
            limited = cos_max * t + sin_max * perp
            out[:, lower] = np.where(too_bent, limited, s)
    return out


def stabilize_pose_sequence(poses: np.ndarray, *, correct_sides: bool = True) -> tuple[np.ndarray, dict]:
    poses, lr_swaps = correct_lr_swaps(poses) if correct_sides else (poses.copy(), 0)
    observed = ~np.isnan(poses[:, 0, 0])
    if observed.sum() < 3:
        return poses, {"lr_swaps_fixed": lr_swaps, "bone_lengths": None}
    lengths = bone_lengths(poses)
    n = len(poses)
    directions = np.empty((n, len(BONES), 3))
    for i, (p, c) in enumerate(BONES):
        vec = poses[:, c] - poses[:, p]
        norm = np.linalg.norm(vec, axis=-1)
        reliable = observed & (norm >= RELIABLE_LENGTH_RATIO * lengths[i])
        base = unit(vec[reliable]).mean(axis=0) if reliable.any() else np.array([0.0, -1.0, 0.0])
        filled = fill_series(unit(np.nan_to_num(vec)), reliable, unit(base))
        directions[:, i] = unit(filled)
    directions = unit(gaussian_smooth(directions, SMOOTH_SIGMA))
    _, forward = torso_frame(directions, lengths)
    directions = clamp_hinges(directions, forward)
    pelvis_height = fill_series(
        np.nan_to_num(poses[:, 0, 1:2]), observed, np.array([0.78])
    )[:, 0]
    pelvis_height = gaussian_smooth(pelvis_height, SMOOTH_SIGMA)
    joints = np.zeros((n, JOINTS, 3))
    joints[:, 0, 1] = pelvis_height
    for i, (p, c) in enumerate(BONES):
        joints[:, c] = joints[:, p] + directions[:, i] * lengths[i]
    return joints, {"lr_swaps_fixed": lr_swaps, "bone_lengths": lengths.tolist()}


def torso_heading(joints: np.ndarray) -> np.ndarray:
    up = unit(joints[:, 8] - joints[:, 0])
    span = joints[:, 11] - joints[:, 14]
    forward = np.cross(span, up)
    return np.arctan2(-forward[:, 2], forward[:, 0])


def smooth_heading(heading: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    unwrapped = np.unwrap(heading)
    smoothed = gaussian_smooth(unwrapped, sigma)
    return (smoothed + math.pi) % (2 * math.pi) - math.pi


BODY_KEYPOINT_PAIRS = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
BODY_KEYPOINTS = slice(5, 17)
KP_CONFIDENCE = 0.5
KP_SWAP_RATIO = 0.6
KP_SWAP_MIN_COST = 25.0


def keypoint_side_costs(kp: np.ndarray, prev: np.ndarray) -> tuple[float, float] | None:
    perm = list(range(17))
    for a, b in BODY_KEYPOINT_PAIRS:
        perm[a], perm[b] = b, a
    conf = (kp[:, 2] > KP_CONFIDENCE) & (prev[:, 2] > KP_CONFIDENCE)
    conf[:5] = False
    swapped_conf = (kp[perm, 2] > KP_CONFIDENCE) & (prev[:, 2] > KP_CONFIDENCE)
    swapped_conf[:5] = False
    if conf.sum() < 4 or swapped_conf.sum() < 4:
        return None
    keep = float(np.linalg.norm(kp[conf, :2] - prev[conf, :2], axis=-1).mean())
    swap = float(np.linalg.norm(kp[perm][swapped_conf, :2] - prev[swapped_conf, :2], axis=-1).mean())
    return keep, swap


def keypoints_swapped(kp: np.ndarray, prev: np.ndarray) -> bool:
    costs = keypoint_side_costs(kp, prev)
    return costs is not None and costs[0] > KP_SWAP_MIN_COST and costs[1] < KP_SWAP_RATIO * costs[0]


def swap_keypoint_sides(kp: np.ndarray) -> np.ndarray:
    out = kp.copy()
    for a, b in KEYPOINT_PAIRS:
        out[a], out[b] = kp[b].copy(), kp[a].copy()
    return out
