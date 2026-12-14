from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MARGIN = 12.0
MIN_RUN = 5
MAX_GAP = 3
PANTS_WEIGHT = 0.5


@dataclass
class Run:
    member: int
    start: int
    end: int
    best: int
    frames: int


def load_prototypes(path: Path, track_ids: int = 10) -> np.ndarray:
    data = json.loads(path.read_text())["prototypes"]
    out = np.zeros((track_ids, 6))
    for p in data:
        out[p["track_id"] - 1] = list(p["bib_lab"]) + list(p["pants_lab"])
    return out


def distances(features: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    bib = np.linalg.norm(features[:, :, None, :3] - prototypes[None, None, :, :3], axis=-1)
    pants_diff = features[:, :, None, 3:] - prototypes[None, None, :, 3:]
    pants = np.linalg.norm(pants_diff, axis=-1)
    pants = np.where(np.isnan(pants), 0.0, pants)
    return bib + PANTS_WEIGHT * pants


def mismatch_runs(features: np.ndarray, prototypes: np.ndarray) -> tuple[list[Run], int, int]:
    dist = distances(features, prototypes)
    observed = ~np.isnan(features[:, :, 0])
    members = np.arange(features.shape[1])
    assigned = dist[:, members, members]
    best = dist.argmin(axis=-1)
    best_d = dist.min(axis=-1)
    bad = observed & (assigned - best_d > MARGIN) & (best != members[None, :])
    runs: list[Run] = []
    for m in range(features.shape[1]):
        frames = np.where(bad[:, m])[0]
        if len(frames) == 0:
            continue
        start = prev = frames[0]
        group = [frames[0]]
        for f in frames[1:]:
            if f - prev <= MAX_GAP:
                group.append(f)
            else:
                runs.append(_run(m, group, best))
                group = [f]
            prev = f
        runs.append(_run(m, group, best))
    kept = [r for r in runs if r.frames >= MIN_RUN]
    return sorted(kept, key=lambda r: -r.frames), int(bad.sum()), int(observed.sum())


def _run(member: int, group: list[int], best: np.ndarray) -> Run:
    winners = best[group, member]
    return Run(member, int(group[0]), int(group[-1]), int(np.bincount(winners).argmax()), len(group))
