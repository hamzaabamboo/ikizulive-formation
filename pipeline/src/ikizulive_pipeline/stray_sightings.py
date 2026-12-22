from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .claim_tracklets import torso_center

SPLIT_SPEED_MPS = 6.0
CHANCE = float(np.log(0.4))
PARTIAL_REWARD = 0.15
SOMEONE_ELSE = float(np.log(0.6))
SOMEONE_ELSE_REWARD = -1.0
LOCKED_REWARD = 1e6
IMPOSSIBLE = 1e5
TOP_SPEED_MPS = 7.0
TORSO_NOISE_M = 0.35
TORSO_NOISE_FRAMES = 3
EDGE_FRAMES = 5
SAME_BODY = 0.15
SWITCH_FRAMES = 5
SLACK_M = 0.1
ACTION_COST = 1.0
SLIVER_REWARD = 0.1
SLIVER_BRIDGE = 6


@dataclass
class Sighting:
    start: int
    stop: int
    first: float
    last: float
    scale: float
    reward: float


def travel_cost(a: Sighting, b: Sighting, fps: float) -> float:
    distance = abs(b.first - a.last) * 2 / (a.scale + b.scale)
    frames = max(1, b.start - a.stop + 1)
    if distance - TORSO_NOISE_M > TOP_SPEED_MPS * (frames + TORSO_NOISE_FRAMES) / fps:
        return IMPOSSIBLE
    return ACTION_COST * max(0.0, distance - SLACK_M) ** 2 * fps / frames


def best_story(sightings: list[Sighting], fps: float) -> list[bool]:
    score, back = np.zeros(len(sightings)), np.full(len(sightings), -1)
    for j, now in enumerate(sightings):
        options = [(0.0, -1)] + [(score[i] - travel_cost(before, now, fps), i) for i, before in enumerate(sightings[:j])]
        top, back[j] = max(options)
        score[j] = top + now.reward
    keep = [False] * len(sightings)
    at = int(score.argmax()) if len(sightings) else -1
    while at >= 0:
        keep[at] = True
        at = int(back[at])
    return keep


def split_sightings(frames: np.ndarray, across: np.ndarray, scale: np.ndarray, reward: np.ndarray, fps: float, bridge: int = 1) -> list[Sighting]:
    if not len(frames):
        return []
    speed = np.abs(np.diff(across)) / scale[1:] * fps / np.diff(frames)
    elsewhere = median_filter((reward < 0).astype(int), size=SWITCH_FRAMES, mode="nearest")
    cuts = np.flatnonzero((np.diff(frames) > bridge) | (speed > SPLIT_SPEED_MPS) | (np.diff(elsewhere) != 0)) + 1
    return [Sighting(int(frames[r[0]]), int(frames[r[-1]]) + 1, float(np.median(across[r[:EDGE_FRAMES]])), float(np.median(across[r[-EDGE_FRAMES:]])), float(scale[r].mean()), float(reward[r].sum()))
            for r in np.split(np.arange(len(frames)), cuts)]


def likeness(rows: list, dancer: dict, column: int, others: dict[int, np.ndarray]) -> float:
    box = dancer["bbox"]
    for _, detection, log_probability in rows:
        if np.abs(np.subtract(detection["bbox"], box)).max() < 1.0:
            best = int(np.argmax(log_probability))
            if best != column and log_probability[best] - np.logaddexp.reduce(log_probability) > SOMEONE_ELSE:
                near = SAME_BODY * (box[3] - box[1])
                if best not in others or np.linalg.norm(others[best] - torso_center(dancer)) < near:
                    return SOMEONE_ELSE_REWARD
            return float(np.clip(log_probability[column] - CHANCE, PARTIAL_REWARD, 1.0))
    return PARTIAL_REWARD


def stray_frames(track: list[dict], rows: list[list], column: int, scale: np.ndarray, locked: set[int], fps: float,
                 others: list[dict[int, np.ndarray]]) -> np.ndarray:
    frames = np.array([i for i, d in enumerate(track) if d["visible"] and not d["occluded"]], int)
    stray = np.zeros(len(track), bool)
    if not len(frames):
        return stray
    across = np.array([torso_center(track[i])[0] for i in frames])
    reward = np.array([LOCKED_REWARD if i in locked else likeness(rows[i], track[i], column, others[i]) for i in frames])
    sightings = split_sightings(frames, across, scale[frames], reward, fps)
    for sighting, kept in zip(sightings, best_story(sightings, fps)):
        if not kept:
            stray[sighting.start:sighting.stop] = True
    return stray


def believable_slivers(known: np.ndarray, across: np.ndarray, slivers: dict[int, float], scale: np.ndarray, fps: float) -> set[int]:
    frames = np.flatnonzero(known)
    hidden = np.array(sorted(i for i in slivers if not known[i]), int)
    if not len(hidden):
        return set()
    seen = split_sightings(frames, across[frames], scale[frames], np.full(len(frames), LOCKED_REWARD), fps)
    found = split_sightings(hidden, np.array([slivers[i] for i in hidden]), scale[hidden], np.full(len(hidden), SLIVER_REWARD), fps, SLIVER_BRIDGE)
    story = sorted(seen + found, key=lambda s: s.start)
    kept = [s for s, keep in zip(story, best_story(story, fps)) if keep and s.reward < LOCKED_REWARD]
    return {int(i) for i in hidden if any(s.start <= i < s.stop for s in kept)}
