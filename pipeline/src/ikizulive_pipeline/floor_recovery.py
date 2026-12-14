from __future__ import annotations

from collections import defaultdict

import numpy as np

from .calibration import project_uv_batch

CONTACT_WINDOW_FRAMES = 20
CONTACT_QUANTILE = 0.80
CONTACT_TOLERANCE_PX = 2.5
LIFT_NOISE_PX = 4.0
ANKLE_CONF = 0.30
MIN_VALID_FRAMES = 8


def _lowest_ankle_v(guarded) -> float:
    la, ra = guarded.keypoints[15], guarded.keypoints[16]
    if guarded.partial or la[2] < ANKLE_CONF or ra[2] < ANKLE_CONF:
        return float("nan")
    return max(float(la[1]), float(ra[1]))


def planted_floor_line(frames: np.ndarray, low_v: np.ndarray) -> np.ndarray:
    valid = np.flatnonzero(np.isfinite(low_v))
    if len(valid) < MIN_VALID_FRAMES:
        return np.full(len(frames), np.nan)
    contacts: list[int] = []
    for i in valid:
        lo = np.searchsorted(frames, frames[i] - CONTACT_WINDOW_FRAMES, side="left")
        hi = np.searchsorted(frames, frames[i] + CONTACT_WINDOW_FRAMES, side="right")
        window = low_v[lo:hi]
        ceiling = float(np.quantile(window[np.isfinite(window)], CONTACT_QUANTILE))
        if low_v[i] >= ceiling - CONTACT_TOLERANCE_PX:
            contacts.append(int(i))
    if len(contacts) < 2:
        return np.full(len(frames), np.nan)
    idx = np.array(contacts)
    return np.interp(frames.astype(np.float64), frames[idx].astype(np.float64), low_v[idx])


def recover_floor_and_lift(cache: list[dict], matrix: np.ndarray) -> dict[str, int]:
    by_track: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fidx, fdata in enumerate(cache):
        for di, det in enumerate(fdata["dets"]):
            by_track[int(det["track_id"])].append((fidx, di))

    lifted = 0
    for occ in by_track.values():
        if len(occ) < MIN_VALID_FRAMES:
            continue
        frames = np.array([f for f, _ in occ], dtype=np.int64)
        low_v = np.array([_lowest_ankle_v(cache[f]["guarded"][di]) for f, di in occ])
        floor_v = planted_floor_line(frames, low_v)
        lift = np.where(np.isfinite(low_v) & np.isfinite(floor_v), np.maximum(0.0, floor_v - low_v), 0.0)
        lift[lift < LIFT_NOISE_PX] = 0.0
        for (f, di), lift_px in zip(occ, lift):
            if lift_px <= 0.0:
                continue
            fdata = cache[f]
            g = fdata["guarded"][di]
            fdata["lift_px"][di] = float(lift_px)
            uv = np.array([[g.foot_u, g.foot_v + lift_px]], dtype=np.float64)
            fdata["xy"][di] = project_uv_batch(uv, matrix)[0]
            lifted += 1
    return {"lifted_detections": lifted}
