from __future__ import annotations

import numpy as np

from .occlusion_estimators import UNISON_CONTEXT, pose_unison

UNISON_MIN_GAP_FRAMES = 60


def _gap_runs(arr: np.ndarray) -> list[tuple[int, int]]:
    missing = np.isnan(arr[:, 0, 0])
    observed = np.flatnonzero(~missing)
    runs = []
    for a, b in zip(observed[:-1], observed[1:]):
        if b - a - 1 >= UNISON_MIN_GAP_FRAMES:
            runs.append((int(a) + 1, int(b) - 1))
    return runs


def fill_long_gaps_with_unison(tracks: dict[int, np.ndarray]) -> int:
    filled = 0
    ids = sorted(tracks)
    for tid in ids:
        arr = tracks[tid]
        others_all = [tracks[k] for k in ids if k != tid]
        for start, end in _gap_runs(arr):
            lo, hi = max(0, start - UNISON_CONTEXT), min(len(arr), end + 1 + UNISON_CONTEXT + 1)
            window = arr[lo:hi]
            hidden = np.zeros(len(window), dtype=bool)
            hidden[start - lo : end - lo + 1] = True
            others = np.stack([o[lo:hi] for o in others_all])
            window_ok = np.zeros(len(window), dtype=bool)
            estimate = pose_unison(window, hidden, window, window_ok, others)
            if np.isnan(estimate).any():
                continue
            arr[start : end + 1] = estimate
            filled += end - start + 1
    return filled
