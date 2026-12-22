from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .pose_kinematics import BONE_INDEX, BONES, clamp_hinges, gaussian_smooth, mirror_permutation, torso_frame, unit

CONTEXT_FRAMES = 45
MIN_CONTEXT = 8
CONTEXT_DECAY = 25.0
LAGS = (-6, -3, 0, 3, 6)
LAG_COST = 0.004
DONOR_COVERAGE = 0.7
EDGE_BLEND_FRAMES = 60.0
TEMPERATURE = 0.05
WHOLE_BODY_SHARE = 0.5
SHORT_RUN = 5
LONG_RUN = 20
MAX_COST = 0.62
MIN_RUN = 5
FLOOR_Y = 0.04
STEADY_WINDOW = 9
STEADY_LIMIT = 0.75
STEADY_ROUNDS = 4
TORSO_BONES = [6, 7, 10, 13]
GROUPS = ([6, 7, 8, 9, 10, 13, 0, 3], [11, 12], [14, 15], [1, 2], [4, 5])


def bone_directions(poses: np.ndarray) -> np.ndarray:
    return unit(np.stack([poses[:, c] - poses[:, p] for p, c in BONES], axis=1))


def mirrored(directions: np.ndarray) -> np.ndarray:
    side = mirror_permutation()
    order = [BONE_INDEX[(side[p], side[c])] for p, c in BONES]
    return directions[:, order] * np.array([-1.0, 1.0, 1.0])


def filled(directions: np.ndarray, seen: np.ndarray) -> np.ndarray:
    index = np.flatnonzero(seen)
    flat = directions.reshape(len(directions), -1)
    t = np.arange(len(directions))
    out = np.stack([np.interp(t, index, flat[index, k]) for k in range(flat.shape[1])], axis=1)
    return unit(out.reshape(directions.shape))


def match_teammates(own: np.ndarray, own_seen: np.ndarray, start: int, stop: int,
                    others: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    total = len(own)
    context = np.r_[np.arange(max(0, start - CONTEXT_FRAMES), start), np.arange(stop, min(total, stop + CONTEXT_FRAMES))]
    context = context[own_seen[context]]
    if len(context) < MIN_CONTEXT:
        return None
    gap = np.arange(start - 1, stop + 1).clip(0, total - 1)
    away = np.where(context < start, start - context, context - stop + 1)
    closeness = np.exp(-away / CONTEXT_DECAY)
    costs, moves = [], []
    for directions, seen in others:
        for lag in LAGS:
            shifted = np.clip(gap + lag, 0, total - 1)
            near = np.clip(context + lag, 0, total - 1)
            usable = seen[near]
            if seen[shifted].mean() < DONOR_COVERAGE or usable.sum() < MIN_CONTEXT:
                continue
            weight = closeness * usable / (closeness * usable).sum()
            for flip in (False, True):
                there = mirrored(directions[near]) if flip else directions[near]
                inside = mirrored(directions[shifted]) if flip else directions[shifted]
                error = np.linalg.norm(own[context] - there, axis=-1)
                costs.append([float((error[:, group].mean(1) * weight).sum()) + LAG_COST * abs(lag) for group in GROUPS])
                moves.append(inside)
    if not costs:
        return None
    costs = np.array(costs)
    whole = costs.mean(1, keepdims=True)
    blended = (1 - WHOLE_BODY_SHARE) * costs + WHOLE_BODY_SHARE * whole
    weights = np.exp(-(blended - blended.min(0)) / TEMPERATURE)
    weights /= weights.sum(0)
    moves = np.stack(moves)
    mix = np.empty_like(moves[0])
    for column, group in enumerate(GROUPS):
        mix[:, group] = np.tensordot(weights[:, column], moves[:, :, group], axes=1)
    mix = unit(mix)
    return float(blended.min(0).mean()), mix[1:-1], mix[0], mix[-1]


def fill_hidden_directions(directions: dict[str, np.ndarray], seen: dict[str, np.ndarray],
                           only: list[tuple[str, int, int]] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    base = {m: filled(directions[m], seen[m]) if seen[m].any() else directions[m] for m in directions}
    result = {m: v.copy() for m, v in base.items()}
    stats = {"runs": 0, "matched": 0}
    if only is None:
        only = []
        for member, mask in seen.items():
            edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)))
            only += [(member, int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_RUN]
    for member, start, stop in only:
        stats["runs"] += 1
        found = match_teammates(base[member], seen[member], start, stop, [(base[m], seen[m]) for m in base if m != member])
        if found is None or found[0] > MAX_COST:
            continue
        stats["matched"] += 1
        _, move, first, last = found
        size = stop - start
        t = (np.arange(1, size + 1) / (size + 1))[:, None, None]
        left = base[member][max(start - 1, 0)] - first if start > 0 else 0.0
        right = base[member][min(stop, len(base[member]) - 1)] - last if stop < len(base[member]) else 0.0
        fade = np.exp(-np.minimum(np.arange(size), np.arange(size)[::-1]) / EDGE_BLEND_FRAMES)[:, None, None]
        transferred = move + ((1 - t) * left + t * right) * fade
        share = np.clip((size - SHORT_RUN) / (LONG_RUN - SHORT_RUN), 0, 1) * np.clip((MAX_COST - found[0]) / (0.4 * MAX_COST), 0, 1)
        result[member][start:stop] = unit((1 - share) * base[member][start:stop] + share * transferred)
    return result, stats


def assemble(directions: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    _, forward = torso_frame(directions, lengths)
    directions = clamp_hinges(directions, forward)
    joints = np.zeros((len(directions), 17, 3))
    for i, (parent, child) in enumerate(BONES):
        joints[:, child] = joints[:, parent] + directions[:, i] * lengths[i]
    joints[:, :, 1] += FLOOR_Y - joints[:, :7, 1].min(axis=1, keepdims=True)
    return joints


def steady_directions(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = directions.copy()
    changed = np.zeros(len(out), bool)
    for _ in range(STEADY_ROUNDS):
        usual = unit(median_filter(out, size=(STEADY_WINDOW, 1, 1), mode="nearest"))
        off = np.linalg.norm(out - usual, axis=-1) > STEADY_LIMIT
        torso = off[:, TORSO_BONES].any(1)
        off[torso] = True
        if not off.any():
            break
        for bone in np.flatnonzero(off.any(0)):
            if (~off[:, bone]).sum() < 2:
                continue
            out[:, bone] = filled(out[:, bone:bone + 1], ~off[:, bone])[:, 0]
        changed |= off.any(1)
    if not changed.any():
        return out, changed
    near = gaussian_filter1d(changed.astype(float), 2.0) > 0.02
    soft = unit(gaussian_smooth(out, 1.2))
    out[near] = soft[near]
    return out, near


def steady_pose(pose: np.ndarray) -> tuple[np.ndarray, int]:
    directions, changed = steady_directions(bone_directions(pose))
    if not changed.any():
        return pose, 0
    lengths = np.median([np.linalg.norm(pose[:, c] - pose[:, p], axis=1) for p, c in BONES], axis=1)
    out = pose.copy()
    out[changed] = assemble(directions, lengths)[changed]
    return out, int(changed.sum())


def fill_hidden_poses(poses: dict[str, np.ndarray], seen: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
    directions = {m: bone_directions(p) for m, p in poses.items()}
    complete, stats = fill_hidden_directions(directions, seen)
    out = {}
    for member, pose in poses.items():
        mask = ~seen[member]
        out[member] = pose.copy()
        if not mask.any() or not seen[member].any():
            continue
        lengths = np.median([np.linalg.norm(pose[seen[member], c] - pose[seen[member], p], axis=1) for p, c in BONES], axis=1)
        rebuilt = assemble(complete[member], lengths)
        soft = gaussian_smooth(rebuilt, 1.0)
        out[member][mask] = soft[mask]
    return out, stats
