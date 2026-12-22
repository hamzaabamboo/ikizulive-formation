from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

TORSO = (5, 6, 11, 12)
JOINT_CONF = 0.3
DUPLICATE_DISTANCE = 0.13
LINK_BASE = 0.07
LINK_PER_FRAME = 0.035
MAX_LINK_GAP = 4
ENTRY_COST = 3.0
MOTION_WEIGHT = 25.0
MIN_CLAIM_FRAMES = 3
MIN_MEAN_PROBABILITY = 0.55
REWARD_FLOOR = -5.0
REWARD_OFFSET = float(np.log(0.4))
EDGE_REACH_PX_PER_FRAME = 0.045
SOURCE_ORDER = {0: 0, 3: 1, 2: 2, 1: 3}


@dataclass
class Candidate:
    frame: int
    center: np.ndarray
    height: float
    log_probability: np.ndarray
    detections: dict[int, dict] = field(default_factory=dict)

    @property
    def best(self) -> dict:
        return self.detections[min(self.detections, key=SOURCE_ORDER.get)]


def torso_center(detection: dict) -> np.ndarray:
    points = detection["keypoints"]
    shoulders = [points[j] for j in TORSO[:2] if points[j][2] >= JOINT_CONF]
    hips = [points[j] for j in TORSO[2:] if points[j][2] >= JOINT_CONF]
    x1, y1, x2, y2 = detection["bbox"]
    if not shoulders:
        return np.array([(x1 + x2) / 2, y1 + 0.35 * (y2 - y1)])
    x, y = (sum(p[k] for p in shoulders) / len(shoulders) for k in (0, 1))
    if not hips:
        return np.array([x, y + 0.13 * (y2 - y1)])
    return np.array([(x + sum(p[0] for p in hips) / len(hips)) / 2, (y + sum(p[1] for p in hips) / len(hips)) / 2])


def frame_candidates(frame: int, rows: list, labelled: list[dict], excluded: list) -> list[Candidate]:
    taken = [(torso_center(d), d["bbox"][3] - d["bbox"][1]) for d in labelled]
    groups: list[Candidate] = []
    for source, detection, log_probability in sorted(rows, key=lambda r: SOURCE_ORDER[r[0]]):
        center = torso_center(detection)
        height = detection["bbox"][3] - detection["bbox"][1]
        if any(np.linalg.norm(center - c) < DUPLICATE_DISTANCE * max(h, height) for c, h in taken):
            continue
        if tuple(detection["bbox"]) in excluded:
            continue
        near = next((g for g in groups if source not in g.detections
                     and np.linalg.norm(center - g.center) < DUPLICATE_DISTANCE * max(g.height, height)), None)
        if near:
            near.detections[source] = detection
            near.log_probability = np.logaddexp(near.log_probability, log_probability) - np.log(2)
        else:
            groups.append(Candidate(frame, center, height, log_probability.copy(), {source: detection}))
    return groups


def best_chain(candidates: dict[int, list[Candidate]], hidden: np.ndarray, member: int,
               known: dict[int, np.ndarray], refused: set[int]) -> tuple[float, list[Candidate]]:
    nodes = []
    for frame in np.flatnonzero(hidden):
        for candidate in candidates.get(int(frame), []):
            if id(candidate) not in refused:
                nodes.append(candidate)
    if not nodes:
        return 0.0, []
    known_frames = np.array(sorted(known))
    score = np.empty(len(nodes))
    back = np.full(len(nodes), -1)
    by_frame = defaultdict(list)
    for i, node in enumerate(nodes):
        by_frame[node.frame].append(i)
    for i, node in enumerate(nodes):
        reward = float(np.clip(node.log_probability[member] - REWARD_OFFSET, REWARD_FLOOR, 1.0))
        options = [(-ENTRY_COST / 2, -1)]
        for gap in range(1, MAX_LINK_GAP + 1):
            for j in by_frame.get(node.frame - gap, []):
                distance = np.linalg.norm(node.center - nodes[j].center) / max(node.height, nodes[j].height)
                if distance < LINK_BASE + LINK_PER_FRAME * gap:
                    options.append((score[j] - MOTION_WEIGHT * distance ** 2 - 0.2 * (gap - 1), j))
        top, back[i] = max(options)
        score[i] = top + reward
        k = np.searchsorted(known_frames, node.frame)
        for other in known_frames[max(0, k - 1):k + 1]:
            reach = node.height * (0.15 + EDGE_REACH_PX_PER_FRAME * abs(int(other) - node.frame))
            if np.linalg.norm(known[int(other)] - node.center) > reach:
                score[i] -= 50
    end = int(score.argmax())
    total = float(score[end]) - ENTRY_COST / 2
    chain = []
    while end >= 0:
        chain.append(nodes[end])
        end = int(back[end])
    return total, chain[::-1]


def claim(tracks: dict[str, list[dict]], candidates: dict[int, list[Candidate]], members: list[str]) -> dict[str, list]:
    claimed: dict[str, list] = {m: [] for m in members}
    hidden = {m: np.array([bool(d["visible"] and d["occluded"]) for d in tracks[m]]) for m in members}
    known = {m: {i: torso_center(d) for i, d in enumerate(tracks[m]) if d["visible"] and not d["occluded"]} for m in members}
    runs = {}
    for m in members:
        edges = np.flatnonzero(np.diff(np.r_[False, hidden[m], False].astype(int)))
        for start, stop in zip(edges[::2], edges[1::2]):
            runs[(m, int(start))] = np.arange(start, stop)
    queue = {}
    refused: dict[tuple[str, int], set[int]] = defaultdict(set)

    def evaluate(key: tuple[str, int]) -> None:
        member, _ = key
        mask = np.zeros(len(hidden[member]), bool)
        frames = runs[key]
        mask[frames] = hidden[member][frames]
        near = {i: known[member][i] for i in _neighbours(known[member], frames)}
        gain, chain = best_chain(candidates, mask, members.index(member), near, refused[key])
        queue[key] = gain, chain

    for key in runs:
        evaluate(key)
    owner = defaultdict(set)
    for key, (_, chain) in queue.items():
        for node in chain:
            owner[id(node)].add(key)
    while queue:
        key = max(queue, key=lambda k: queue[k][0])
        gain, chain = queue[key]
        if gain <= 0:
            break
        member = key[0]
        column = members.index(member)
        mean = float(np.exp(np.mean([n.log_probability[column] for n in chain])))
        if len(chain) < MIN_CLAIM_FRAMES or mean < MIN_MEAN_PROBABILITY:
            refused[key] |= {id(node) for node in chain}
            evaluate(key)
            for node in queue[key][1]:
                owner[id(node)].add(key)
            continue
        dirty = {key}
        for node in chain:
            claimed[member].append(node)
            hidden[member][node.frame] = False
            known[member][node.frame] = node.center
            candidates[node.frame] = [c for c in candidates[node.frame] if c is not node]
            dirty |= owner[id(node)] & set(queue)
        for other in dirty:
            evaluate(other)
            for node in queue[other][1]:
                owner[id(node)].add(other)
    return claimed


def _neighbours(known: dict[int, np.ndarray], frames: np.ndarray) -> list[int]:
    if not len(frames):
        return []
    low, high = int(frames[0]), int(frames[-1])
    inside = [i for i in range(low, high + 1) if i in known]
    before = next((i for i in range(low - 1, max(-1, low - 300), -1) if i in known), None)
    after = next((i for i in range(high + 1, high + 300) if i in known), None)
    return [i for i in (before, *inside, after) if i is not None]
