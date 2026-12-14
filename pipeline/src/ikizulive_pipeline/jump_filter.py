from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .height_guard import HeightModel
from .pose_lift import TARGET_STANDING_HEIGHT_M
from .smoothing import (
    bridge_short_visibility_gaps,
    smooth_visible_segment,
    split_contiguous_visible_segments,
    suppress_isolated_strobe_blips,
)


AIRBORNE_Z_M = 0.10
MIN_AIRBORNE_FRAMES = 3
MIN_EXP_H_PX = 40.0
Z_SMOOTH_WINDOW = 5


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _estimate_lift_heights(seg: list[dict]) -> tuple[int, float]:
    n = len(seg)
    if n == 0:
        return 0, 0.0
    lift_px = np.array(
        [float(f.get("lift_px", 0.0)) if f.get("_observed", False) else 0.0 for f in seg], dtype=np.float64
    )
    exp_h = np.array([float(f["exp_h"]) for f in seg], dtype=np.float64)
    z = lift_px * TARGET_STANDING_HEIGHT_M / np.maximum(MIN_EXP_H_PX, exp_h)
    for a, b in _contiguous_runs(z > 0.0):
        if b - a >= Z_SMOOTH_WINDOW:
            z[a:b] = savgol_filter(z[a:b], window_length=Z_SMOOTH_WINDOW, polyorder=2)
    z = np.clip(z, 0.0, None)
    airborne = np.zeros(n, dtype=bool)
    for a, b in _contiguous_runs(z > AIRBORNE_Z_M):
        if b - a >= MIN_AIRBORNE_FRAMES:
            airborne[a:b] = True
    for idx, f in enumerate(seg):
        f["z"] = round(float(z[idx]) if airborne[idx] else 0.0, 3)
        f["is_airborne"] = bool(airborne[idx])
    jump_runs = _contiguous_runs(airborne)
    peak = float(np.max(z[airborne])) if np.any(airborne) else 0.0
    return len(jump_runs), peak


def process_jumps_and_smooth(
    trajectories: dict[int, list[dict]],
    fps: float,
    frame_times: list[float] | None = None,
    height_model: HeightModel | None = None,
) -> tuple[dict[int, list[dict]], dict[str, float | int]]:
    if frame_times is None:
        max_len = max((len(v) for v in trajectories.values()), default=0)
        frame_times = [i / fps for i in range(max_len)]
    blips_suppressed = suppress_isolated_strobe_blips(trajectories, max_blip_frames=3, min_inv_pad=8)
    gaps_bridged = bridge_short_visibility_gaps(trajectories, frame_times=frame_times, max_gap_frames=5)
    blips_suppressed += suppress_isolated_strobe_blips(trajectories, max_blip_frames=3, min_inv_pad=8)
    total_jumps = 0
    peak_z = 0.0
    post_smooth_limb_fixes = 0
    for frames in trajectories.values():
        for seg in split_contiguous_visible_segments(frames):
            j_cnt, seg_peak = _estimate_lift_heights(seg)
            total_jumps += j_cnt
            peak_z = max(peak_z, seg_peak)
            post_smooth_limb_fixes += smooth_visible_segment(seg, fps, height_model=height_model)
    return trajectories, {
        "blips_suppressed": blips_suppressed,
        "gaps_bridged": gaps_bridged,
        "jump_count": total_jumps,
        "peak_z": round(peak_z, 3),
        "post_smooth_limb_fixes": post_smooth_limb_fixes,
        "post_smooth_teleports_stripped": 0,
    }
