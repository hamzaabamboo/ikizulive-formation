from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .kinematic_fit import fit_member_positions
from .pose_lift import FLOOR_ANKLE_Y_M

STAGE_X_MIN = -5.5
STAGE_X_MAX = 5.5
STAGE_Y_MIN = -0.5
STAGE_Y_MAX = 6.5
STAGE_MARGIN_M = 1.5
MAX_SPEED_MPS = 4.5

LOWER_BODY_H36M_INDICES = (0, 1, 2, 3, 4, 5, 6)


def ground_pose3d(pose: np.ndarray, floor_y: float = FLOOR_ANKLE_Y_M) -> np.ndarray:
    out = pose.astype(np.float64, copy=True)
    min_lower = float(np.min(out[list(LOWER_BODY_H36M_INDICES), 1]))
    out[:, 1] += floor_y - min_lower
    return out


def _in_stage_bounds(x: float, y: float) -> bool:
    return (
        STAGE_X_MIN - STAGE_MARGIN_M <= x <= STAGE_X_MAX + STAGE_MARGIN_M
        and STAGE_Y_MIN - STAGE_MARGIN_M <= y <= STAGE_Y_MAX + STAGE_MARGIN_M
    )


def _drop_off_stage_observations(trajectories: dict[int, list[dict]]) -> int:
    dropped = 0
    for frames_list in trajectories.values():
        for item in frames_list:
            if item.get("visible", False) and not _in_stage_bounds(float(item["x"]), float(item["y"])):
                item["visible"] = False
                item["_observed"] = False
                dropped += 1
    return dropped


def _observed_frame_indices(trajectories: dict[int, list[dict]]) -> list[int]:
    return [
        int(item["frame_idx"])
        for frames_list in trajectories.values()
        for item in frames_list
        if item.get("visible", False) and item.get("_observed", not item.get("occluded", False))
    ]


def _blend_heading(ha: float, hb: float, alpha: float) -> float:
    hx = (1.0 - alpha) * math.cos(ha) + alpha * math.cos(hb)
    hy = (1.0 - alpha) * math.sin(ha) + alpha * math.sin(hb)
    return math.atan2(hy, hx) if (hx != 0.0 or hy != 0.0) else ha


def _blend_keypoints_occluded(
    kpts_a: list[tuple[float, float, float]],
    kpts_b: list[tuple[float, float, float]],
    alpha: float,
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for ka, kb in zip(kpts_a, kpts_b):
        ca, cb = float(ka[2]), float(kb[2])
        if ca >= 0.20 and cb >= 0.20:
            u = (1.0 - alpha) * float(ka[0]) + alpha * float(kb[0])
            v = (1.0 - alpha) * float(ka[1]) + alpha * float(kb[1])
            out.append((u, v, 0.0))
        elif ca >= 0.20:
            out.append((float(ka[0]), float(ka[1]), 0.0))
        elif cb >= 0.20:
            out.append((float(kb[0]), float(kb[1]), 0.0))
        else:
            out.append((0.0, 0.0, 0.0))
    return out


def _make_occluded_obs(
    frame_idx: int,
    tid: int,
    member_id: str,
    x: float,
    y: float,
    heading: float,
    bbox: tuple[float, float, float, float],
    foot_uv: tuple[float, float],
    keypoints: list[tuple[float, float, float]],
    exp_h: float,
) -> dict:
    xr = round(float(x), 3)
    yr = round(float(y), 3)
    return {
        "frame_idx": frame_idx,
        "track_id": tid,
        "member_id": member_id,
        "x": xr,
        "y": yr,
        "z": 0.0,
        "is_airborne": False,
        "raw_x": xr,
        "raw_y": yr,
        "occluded": True,
        "visible": True,
        "partial": False,
        "anchor": None,
        "heading": heading,
        "bbox": bbox,
        "foot_uv": foot_uv,
        "keypoints": keypoints,
        "pose_3d": None,
        "confidence": 0.0,
        "exp_h": exp_h,
        "_observed": False,
    }


def _interp_gap_xy(
    frames_list: list[dict],
    obs_indices: list[int],
    pos: int,
    frame_times: list[float],
) -> tuple[np.ndarray, np.ndarray, bool]:
    ia = obs_indices[pos]
    ib = obs_indices[pos + 1]
    obs_a = frames_list[ia]
    obs_b = frames_list[ib]
    xa, ya = float(obs_a["x"]), float(obs_a["y"])
    xb, yb = float(obs_b["x"]), float(obs_b["y"])
    t_span = max(1e-4, frame_times[ib] - frame_times[ia])
    alphas = np.array([(frame_times[k] - frame_times[ia]) / t_span for k in range(ia + 1, ib)], dtype=np.float64)
    lx = xa + alphas * (xb - xa)
    ly = ya + alphas * (yb - ya)
    return lx, ly, True


def _kpts_aligned(cur_kpts: list[tuple[float, float, float]], cached_kpts: np.ndarray) -> bool:
    cur = np.array(cur_kpts, dtype=np.float64)
    conf_cur = cur[:, 2] >= 0.30
    conf_old = cached_kpts[:, 2] >= 0.30
    if not np.array_equal(conf_cur, conf_old):
        return False
    if not np.any(conf_cur):
        return False
    err = float(np.mean(np.hypot(cur[conf_cur, 0] - cached_kpts[conf_cur, 0], cur[conf_cur, 1] - cached_kpts[conf_cur, 1])))
    return err <= 2.5


def ensure_all_10_on_stage(
    trajectories: dict[int, list[dict]],
    fps: float,
    active_start: int | None = None,
    active_end: int | None = None,
    poses_by_tid: dict[int, np.ndarray] | None = None,
    masks_by_tid: dict[int, np.ndarray] | None = None,
    frame_times: list[float] | None = None,
    cached_kpts_by_tid: dict[int, np.ndarray] | None = None,
    matrix: np.ndarray | None = None,
) -> dict[str, int | float]:
    if frame_times is None:
        max_len = max((len(v) for v in trajectories.values()), default=0)
        frame_times = [i / fps for i in range(max_len)]

    off_stage_dropped = _drop_off_stage_observations(trajectories)
    obs_frames = _observed_frame_indices(trajectories)
    if not obs_frames:
        return {
            "active_start": 0,
            "active_end": 0,
            "observed_frames": 0,
            "occluded_filled": 0,
            "leading_filled": 0,
            "trailing_filled": 0,
            "interior_filled": 0,
            "pchip_gaps": 0,
            "linear_fallback_gaps": 0,
        }

    if active_start is None:
        active_start = min(obs_frames)
    if active_end is None:
        active_end = max(obs_frames)

    poses_map = poses_by_tid or {}
    masks_map = masks_by_tid or {}
    kpts_cache_map = cached_kpts_by_tid or {}

    observed_frames = 0
    leading_filled = 0
    trailing_filled = 0
    interior_filled = 0
    pchip_gaps = 0
    linear_fallback_gaps = 0
    pose3d_aligned = 0
    pose3d_invalidated = 0
    pose3d_fallback = 0
    max_shift = 0.0

    for tid in sorted(trajectories.keys()):
        frames_list = trajectories[tid]
        obs_indices = [
            i
            for i, item in enumerate(frames_list)
            if item.get("visible", False) and item.get("_observed", not item.get("occluded", False))
        ]
        if not obs_indices:
            continue

        mid = frames_list[obs_indices[0]]["member_id"]
        pose_arr = poses_map.get(tid)
        mask_arr = masks_map.get(tid)
        ck_arr = kpts_cache_map.get(tid)

        for i in obs_indices:
            fidx = int(frames_list[i]["frame_idx"])
            frames_list[i]["occluded"] = False
            frames_list[i]["_observed"] = True
            in_cache = pose_arr is not None and mask_arr is not None and fidx < len(mask_arr) and bool(mask_arr[fidx])
            aligned = in_cache and (ck_arr is None or _kpts_aligned(frames_list[i]["keypoints"], ck_arr[fidx]))
            if aligned:
                p = pose_arr[fidx]
                min_lower = float(np.min(p[list(LOWER_BODY_H36M_INDICES), 1]))
                frames_list[i]["pose_3d"] = ground_pose3d(p) if min_lower < FLOOR_ANKLE_Y_M else p.astype(np.float64, copy=True)
                if active_start <= fidx <= active_end:
                    pose3d_aligned += 1
            else:
                frames_list[i]["pose_3d"] = None
                if active_start <= fidx <= active_end:
                    if in_cache:
                        pose3d_invalidated += 1
                    else:
                        pose3d_fallback += 1
            if active_start <= fidx <= active_end:
                observed_frames += 1

        first_obs = obs_indices[0]
        obs0 = frames_list[first_obs]
        zero_kpts0 = [(float(k[0]), float(k[1]), 0.0) for k in obs0["keypoints"]]
        for k in range(active_start, min(first_obs, active_end + 1)):
            frames_list[k] = _make_occluded_obs(
                frame_idx=int(frames_list[k]["frame_idx"]),
                tid=tid,
                member_id=mid,
                x=float(obs0["x"]),
                y=float(obs0["y"]),
                heading=float(obs0["heading"]),
                bbox=tuple(float(v) for v in obs0["bbox"]),
                foot_uv=(float(obs0["foot_uv"][0]), float(obs0["foot_uv"][1])),
                keypoints=zero_kpts0,
                exp_h=float(obs0["exp_h"]),
            )
            leading_filled += 1

        for pos in range(len(obs_indices) - 1):
            ia = obs_indices[pos]
            ib = obs_indices[pos + 1]
            if ib - ia <= 1 or ib <= active_start or ia >= active_end:
                continue
            obs_a = frames_list[ia]
            obs_b = frames_list[ib]
            px, py, used_linear = _interp_gap_xy(frames_list, obs_indices, pos, frame_times)
            if used_linear:
                linear_fallback_gaps += 1
            else:
                pchip_gaps += 1

            ha, hb = float(obs_a["heading"]), float(obs_b["heading"])
            ba, bb = obs_a["bbox"], obs_b["bbox"]
            ua, ub = obs_a["foot_uv"], obs_b["foot_uv"]
            eha, ehb = float(obs_a["exp_h"]), float(obs_b["exp_h"])
            for k in range(max(active_start, ia + 1), min(active_end + 1, ib)):
                alpha = (k - ia) / (ib - ia)
                idx_g = k - (ia + 1)
                frames_list[k] = _make_occluded_obs(
                    frame_idx=int(frames_list[k]["frame_idx"]),
                    tid=tid,
                    member_id=mid,
                    x=float(px[idx_g]),
                    y=float(py[idx_g]),
                    heading=_blend_heading(ha, hb, alpha),
                    bbox=tuple((1.0 - alpha) * float(ba[m]) + alpha * float(bb[m]) for m in range(4)),
                    foot_uv=(
                        (1.0 - alpha) * float(ua[0]) + alpha * float(ub[0]),
                        (1.0 - alpha) * float(ua[1]) + alpha * float(ub[1]),
                    ),
                    keypoints=_blend_keypoints_occluded(obs_a["keypoints"], obs_b["keypoints"], alpha),
                    exp_h=(1.0 - alpha) * eha + alpha * ehb,
                )
                interior_filled += 1

        last_obs = obs_indices[-1]
        obsl = frames_list[last_obs]
        zero_kptsl = [(float(k[0]), float(k[1]), 0.0) for k in obsl["keypoints"]]
        for k in range(max(active_start, last_obs + 1), active_end + 1):
            frames_list[k] = _make_occluded_obs(
                frame_idx=int(frames_list[k]["frame_idx"]),
                tid=tid,
                member_id=mid,
                x=float(obsl["x"]),
                y=float(obsl["y"]),
                heading=float(obsl["heading"]),
                bbox=tuple(float(v) for v in obsl["bbox"]),
                foot_uv=(float(obsl["foot_uv"][0]), float(obsl["foot_uv"][1])),
                keypoints=zero_kptsl,
                exp_h=float(obsl["exp_h"]),
            )
            trailing_filled += 1

        if matrix is not None:
            max_shift = max(max_shift, fit_member_positions(frames_list, frame_times, active_start, active_end, matrix))

    occluded_filled = leading_filled + interior_filled + trailing_filled
    return {
        "active_start": active_start,
        "active_end": active_end,
        "observed_frames": observed_frames,
        "occluded_filled": occluded_filled,
        "leading_filled": leading_filled,
        "trailing_filled": trailing_filled,
        "interior_filled": interior_filled,
        "pchip_gaps": pchip_gaps,
        "linear_fallback_gaps": linear_fallback_gaps,
        "off_stage_observations_dropped": off_stage_dropped,
        "pose3d_aligned": pose3d_aligned,
        "pose3d_invalidated": pose3d_invalidated,
        "pose3d_fallback": pose3d_fallback,
        "max_observed_shift_m": round(max_shift, 3),
    }
