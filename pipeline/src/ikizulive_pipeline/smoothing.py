from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, filtfilt

from .height_guard import LIMB_SEGMENTS, TORSO_SEGMENTS, HeightModel, expected_height_px

MAX_SPEED_MPS = 4.5
KEYPOINT_CUTOFF_HZ = 6.0


def split_contiguous_visible_segments(frames: list[dict]) -> list[list[dict]]:
    segments: list[list[dict]] = []
    for item in frames:
        if not item.get("visible", True):
            continue
        if (
            not segments
            or not segments[-1][-1].get("visible", True)
            or int(item["frame_idx"]) - int(segments[-1][-1]["frame_idx"]) != 1
        ):
            segments.append([item])
        else:
            segments[-1].append(item)
    return segments


def _rolling_median_1d(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    if n <= 2 or window <= 1:
        return arr.copy()
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 3:
        return arr.copy()
    pad = w // 2
    padded = np.pad(arr.astype(np.float64), (pad, pad), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, w)
    return np.nanmedian(windows, axis=1)


def _zero_phase_lowpass(arr: np.ndarray, cutoff_hz: float, fps: float, med_win: int) -> np.ndarray:
    out = _rolling_median_1d(arr, med_win)
    n = len(out)
    if n < 12 or fps <= 2.0 * cutoff_hz:
        return out
    wn = min(0.95, cutoff_hz / (0.5 * fps))
    b, a = butter(2, wn, btype="low")
    return filtfilt(b, a, out)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        runs.append((i, j + 1))
        i = j + 1
    return runs


def _enforce_clean_limbs_after_smooth(seg: list[dict], height_model: HeightModel | None = None) -> int:
    fixed = 0
    for f in seg:
        kpts = [list(k) for k in f["keypoints"]]
        l_sh, r_sh = kpts[5], kpts[6]
        l_hp, r_hp = kpts[11], kpts[12]
        sh_pts = [p[1] for p in (l_sh, r_sh) if p[2] >= 0.30]
        hp_pts = [p[1] for p in (l_hp, r_hp) if p[2] >= 0.30]
        if height_model is not None and sh_pts:
            sh_v = sum(sh_pts) / len(sh_pts)
            hip_v = (sum(hp_pts) / len(hp_pts)) if hp_pts else None
            verify_eh = expected_height_px(sh_v, hip_v, height_model)
        else:
            verify_eh = float(f.get("exp_h", 200.0))
        eh = min(float(f.get("exp_h", verify_eh)), verify_eh)
        for a, b in TORSO_SEGMENTS:
            if kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                if math.hypot(round(kpts[a][0], 1) - round(kpts[b][0], 1), round(kpts[a][1], 1) - round(kpts[b][1], 1)) > 0.72 * eh:
                    kpts[b][2] = 0.0
                    fixed += 1
        if height_model is not None and sh_pts:
            hp_pts_after = [p[1] for p in (kpts[11], kpts[12]) if p[2] >= 0.30]
            eh = min(eh, expected_height_px(sum(sh_pts) / len(sh_pts), (sum(hp_pts_after) / len(hp_pts_after)) if hp_pts_after else None, height_model))
        for a, b in LIMB_SEGMENTS:
            if kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                if math.hypot(round(kpts[a][0], 1) - round(kpts[b][0], 1), round(kpts[a][1], 1) - round(kpts[b][1], 1)) > 0.52 * eh:
                    kpts[b][2] = 0.0
                    fixed += 1
        f["keypoints"] = [(float(k[0]), float(k[1]), float(k[2])) for k in kpts]
        if kpts[5][2] >= 0.30 and kpts[6][2] >= 0.30:
            f["heading"] = round(math.atan2(-(kpts[6][1] - kpts[5][1]), -(kpts[6][0] - kpts[5][0])), 4)
    return fixed


def make_invisible_obs(fidx: int, tid: int, member_id: str) -> dict:
    return {
        "frame_idx": fidx,
        "track_id": tid,
        "member_id": member_id,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "is_airborne": False,
        "raw_x": 0.0,
        "raw_y": 0.0,
        "occluded": False,
        "visible": False,
        "partial": False,
        "anchor": None,
        "heading": 0.0,
        "bbox": (0.0, 0.0, 0.0, 0.0),
        "foot_uv": (0.0, 0.0),
        "keypoints": [(0.0, 0.0, 0.0)] * 17,
        "confidence": 0.0,
        "exp_h": 200.0,
        "_observed": False,
    }


def suppress_isolated_strobe_blips(
    trajectories: dict[int, list[dict]],
    max_blip_frames: int = 3,
    min_inv_pad: int = 8,
) -> int:
    suppressed = 0
    for tid, frames_list in trajectories.items():
        n = len(frames_list)
        mid = frames_list[0]["member_id"] if frames_list else ""
        i = 0
        while i < n:
            if not frames_list[i].get("visible", True):
                i += 1
                continue
            j = i
            while j + 1 < n and frames_list[j + 1].get("visible", True):
                j += 1
            run_len = j - i + 1
            if run_len <= max_blip_frames and i >= min_inv_pad and (n - 1 - j) >= min_inv_pad:
                left_ok = all(not frames_list[k].get("visible", True) for k in range(i - min_inv_pad, i))
                right_ok = all(not frames_list[k].get("visible", True) for k in range(j + 1, j + 1 + min_inv_pad))
                if left_ok and right_ok:
                    for k in range(i, j + 1):
                        frames_list[k] = make_invisible_obs(frames_list[k]["frame_idx"], tid, mid)
                        suppressed += 1
            i = j + 1
    return suppressed


def _blend_keypoints_zero_conf(
    kpts_a: list[tuple[float, float, float]],
    kpts_b: list[tuple[float, float, float]],
    alpha: float,
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for ka, kb in zip(kpts_a, kpts_b):
        ca, cb = float(ka[2]), float(kb[2])
        if ca >= 0.20 and cb >= 0.20:
            out.append((
                (1.0 - alpha) * float(ka[0]) + alpha * float(kb[0]),
                (1.0 - alpha) * float(ka[1]) + alpha * float(kb[1]),
                0.0,
            ))
        elif ca >= 0.20:
            out.append((float(ka[0]), float(ka[1]), 0.0))
        elif cb >= 0.20:
            out.append((float(kb[0]), float(kb[1]), 0.0))
        else:
            out.append((0.0, 0.0, 0.0))
    return out


def bridge_short_visibility_gaps(
    trajectories: dict[int, list[dict]],
    frame_times: list[float],
    max_gap_frames: int = 5,
) -> int:
    bridged = 0
    for tid, frames_list in trajectories.items():
        n = len(frames_list)
        i = 0
        while i < n:
            if frames_list[i].get("visible", True):
                i += 1
                continue
            j = i
            while j + 1 < n and not frames_list[j + 1].get("visible", True):
                j += 1
            gap = j - i + 1
            if i > 0 and j < n - 1 and 1 <= gap <= max_gap_frames:
                fa = i - 1
                fb = j + 1
                obs_a = frames_list[fa]
                obs_b = frames_list[fb]
                dt = max(1e-4, frame_times[fb] - frame_times[fa])
                if math.hypot(float(obs_b["x"]) - float(obs_a["x"]), float(obs_b["y"]) - float(obs_a["y"])) <= MAX_SPEED_MPS * dt:
                    ha, hb = float(obs_a["heading"]), float(obs_b["heading"])
                    for k in range(i, j + 1):
                        alpha = (k - fa) / (fb - fa)
                        hx = (1.0 - alpha) * math.cos(ha) + alpha * math.cos(hb)
                        hy = (1.0 - alpha) * math.sin(ha) + alpha * math.sin(hb)
                        heading = math.atan2(hy, hx) if (hx != 0.0 or hy != 0.0) else ha
                        ba, bb = obs_a["bbox"], obs_b["bbox"]
                        bbox = tuple((1.0 - alpha) * float(ba[m]) + alpha * float(bb[m]) for m in range(4))
                        ua, ub = obs_a["foot_uv"], obs_b["foot_uv"]
                        foot_uv = ((1.0 - alpha) * float(ua[0]) + alpha * float(ub[0]), (1.0 - alpha) * float(ua[1]) + alpha * float(ub[1]))
                        xr = (1.0 - alpha) * float(obs_a["x"]) + alpha * float(obs_b["x"])
                        yr = (1.0 - alpha) * float(obs_a["y"]) + alpha * float(obs_b["y"])
                        frames_list[k] = {
                            "frame_idx": int(frames_list[k]["frame_idx"]),
                            "track_id": tid,
                            "member_id": obs_a["member_id"],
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
                            "keypoints": _blend_keypoints_zero_conf(obs_a["keypoints"], obs_b["keypoints"], alpha),
                            "confidence": 0.0,
                            "exp_h": (1.0 - alpha) * float(obs_a["exp_h"]) + alpha * float(obs_b["exp_h"]),
                            "_observed": False,
                        }
                        bridged += 1
            i = j + 1
    return bridged


def _apply_keypoint_hysteresis(kpt_arr: np.ndarray, obs_mask: np.ndarray) -> None:
    n = kpt_arr.shape[0]
    if n == 0:
        return
    for j in range(5, 17):
        confs = kpt_arr[:, j, 2]
        on = np.zeros(n, dtype=bool)
        state = bool(obs_mask[0] and confs[0] >= 0.35)
        for t in range(n):
            if not obs_mask[t]:
                state = False
                on[t] = False
                continue
            c = float(confs[t])
            state = (c >= 0.20) if state else (c >= 0.35)
            on[t] = state
        for t in range(1, n - 1):
            if obs_mask[t] and on[t - 1] and not on[t] and on[t + 1]:
                on[t] = True
                if confs[t] < 0.20:
                    kpt_arr[t, j, 0] = 0.5 * (kpt_arr[t - 1, j, 0] + kpt_arr[t + 1, j, 0])
                    kpt_arr[t, j, 1] = 0.5 * (kpt_arr[t - 1, j, 1] + kpt_arr[t + 1, j, 1])
        kpt_arr[on, j, 2] = np.maximum(kpt_arr[on, j, 2], 0.32)
        kpt_arr[~on, j, 2] = np.minimum(kpt_arr[~on, j, 2], 0.15)
        kpt_arr[~obs_mask, j, 2] = 0.0


def smooth_visible_segment(
    seg: list[dict],
    fps: float,
    height_model: HeightModel | None = None,
) -> int:
    n = len(seg)
    if n == 0:
        return 0

    obs_mask = np.array([bool(f.get("_observed", not f.get("occluded", False))) for f in seg], dtype=bool)
    kpt_arr = np.array([f["keypoints"] for f in seg], dtype=np.float64)
    _apply_keypoint_hysteresis(kpt_arr, obs_mask)
    for j in range(17):
        conf_mask = obs_mask & (kpt_arr[:, j, 2] >= 0.30)
        for s, e in _contiguous_runs(conf_mask):
            kpt_arr[s:e, j, 0] = _zero_phase_lowpass(kpt_arr[s:e, j, 0], cutoff_hz=KEYPOINT_CUTOFF_HZ, fps=fps, med_win=3)
            kpt_arr[s:e, j, 1] = _zero_phase_lowpass(kpt_arr[s:e, j, 1], cutoff_hz=KEYPOINT_CUTOFF_HZ, fps=fps, med_win=3)

    for idx, f in enumerate(seg):
        f["keypoints"] = [
            (float(kpt_arr[idx, j, 0]), float(kpt_arr[idx, j, 1]), float(kpt_arr[idx, j, 2]))
            for j in range(17)
        ]

    return _enforce_clean_limbs_after_smooth(seg, height_model=height_model)


from .stage_fill import ensure_all_10_on_stage

__all__ = [
    "bridge_short_visibility_gaps",
    "ensure_all_10_on_stage",
    "make_invisible_obs",
    "smooth_visible_segment",
    "split_contiguous_visible_segments",
    "suppress_isolated_strobe_blips",
]
