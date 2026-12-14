from __future__ import annotations

import math
from bisect import bisect_left

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import MemberPrototype, appearance_distance
from .gap_recovery import MAX_SPEED_MPS, enforce_frame_exclusivity, make_visible_obs

MAX_APPEARANCE_COST = 7.0
MIN_MEMBER_MARGIN = 1.0
MAX_OVERLAP = 0.6
MIN_TORSO_RATIO = 0.09
PROJECTION_NOISE_M = 0.5
INF = 1e9


def _neighbour_ok(frames: list[int], obs_map: dict[int, dict], f: int, x: float, y: float, frame_times: list[float]) -> bool:
    i = bisect_left(frames, f)
    for j in (i - 1, i):
        if 0 <= j < len(frames):
            g = frames[j]
            dt = max(1e-4, abs(frame_times[f] - frame_times[g]))
            if math.hypot(obs_map[g]["x"] - x, obs_map[g]["y"] - y) > MAX_SPEED_MPS * dt + PROJECTION_NOISE_M:
                return False
    return True


def _claimed(per_member: dict[int, dict[int, dict]]) -> dict[int, set[int]]:
    claimed: dict[int, set[int]] = {}
    for obs_map in per_member.values():
        for f, obs in obs_map.items():
            if obs.get("_det_idx", -1) >= 0:
                claimed.setdefault(f, set()).add(int(obs["_det_idx"]))
    return claimed


def claim_free_detections(
    cache: list[dict],
    per_member: dict[int, dict[int, dict]],
    prototypes: list[MemberPrototype],
    frame_times: list[float],
    active_range: tuple[int, int] | None,
) -> int:
    if active_range is None:
        return 0
    protos = {p.track_id: p for p in prototypes}
    claimed = _claimed(per_member)
    sorted_frames = {tid: sorted(om) for tid, om in per_member.items()}
    added = 0
    for f in range(active_range[0], active_range[1] + 1):
        fdata = cache[f]
        taken = claimed.get(f, set())
        free = [di for di in range(len(fdata["dets"])) if di not in taken and bool(fdata["bib_valid"][di]) and fdata["overlaps"][di] < MAX_OVERLAP]
        missing = [tid for tid in protos if f not in per_member[tid]]
        if not free or not missing:
            continue
        cost = np.full((len(missing), len(free)), INF)
        for mi, tid in enumerate(missing):
            for k, di in enumerate(free):
                g = fdata["guarded"][di]
                if float(fdata["torso_width"][di]) < MIN_TORSO_RATIO * float(g.exp_h):
                    continue
                db, dp, _ = appearance_distance(
                    fdata["bib_lab"][di], True, fdata["pants_lab"][di], bool(fdata["pants_valid"][di]),
                    protos[tid], torso_width=float(fdata["torso_width"][di]), exp_h=float(g.exp_h),
                )
                cost[mi, k] = 0.25 * db + 0.22 * dp
        rows, cols = linear_sum_assignment(cost)
        for mi, k in zip(rows, cols):
            c = float(cost[mi, k])
            if c >= MAX_APPEARANCE_COST:
                continue
            others = [float(cost[mj, k]) for mj in range(len(missing)) if mj != mi]
            if others and min(others) - c < MIN_MEMBER_MARGIN:
                continue
            tid, di = missing[mi], free[k]
            dx, dy = float(fdata["xy"][di, 0]), float(fdata["xy"][di, 1])
            if not _neighbour_ok(sorted_frames[tid], per_member[tid], f, dx, dy, frame_times):
                continue
            obs = make_visible_obs(f, tid, protos[tid].member_id, fdata["dets"][di], fdata["guarded"][di], dx, dy, di)
            obs["_recovered"] = True
            per_member[tid][f] = obs
            sorted_frames[tid].insert(bisect_left(sorted_frames[tid], f), f)
            claimed.setdefault(f, set()).add(di)
            added += 1
    enforce_frame_exclusivity(per_member)
    return added
