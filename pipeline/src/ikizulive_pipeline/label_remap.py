from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MIN_IOU = 0.3

BoxLabels = dict[int, dict[str, list[float]]]
TrackLabels = dict[int, dict[int, str]]


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_keyframe_labels(path: Path) -> BoxLabels | TrackLabels:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if all(isinstance(v, list) for frame in data.values() for v in frame.values()):
        return {int(f): {str(m): [float(x) for x in box] for m, box in frame.items()} for f, frame in data.items()}
    return {int(f): {int(t): str(m) for t, m in frame.items()} for f, frame in data.items()}


def _is_box_labels(labels: BoxLabels | TrackLabels) -> bool:
    return any(isinstance(k, str) for frame in labels.values() for k in frame)


def _resolve_boxes(labels: BoxLabels, frames: list[dict]) -> tuple[TrackLabels, int]:
    resolved: TrackLabels = {}
    matched = 0
    for fidx, members in labels.items():
        dets = [(d["track_id"], d["bbox"]) for d in frames[fidx]["detections"]] if fidx < len(frames) else []
        names = list(members)
        if not dets:
            continue
        iou = np.array([[_iou(members[m], box) for _, box in dets] for m in names])
        rows, cols = linear_sum_assignment(-iou)
        resolved[fidx] = {dets[c][0]: names[r] for r, c in zip(rows, cols) if iou[r, c] >= MIN_IOU}
        matched += len(resolved[fidx])
    return resolved, matched


def _resolve_track_ids(labels: TrackLabels, frames: list[dict]) -> tuple[TrackLabels, int]:
    resolved: TrackLabels = {}
    for fidx, tracks in labels.items():
        present = {d["track_id"] for d in frames[fidx]["detections"]} if fidx < len(frames) else set()
        if set(tracks) <= present:
            resolved[fidx] = dict(tracks)
    return resolved, sum(len(v) for v in resolved.values())


def resolve_labels(labels: BoxLabels | TrackLabels, frames: list[dict]) -> tuple[TrackLabels, dict]:
    if not labels:
        return {}, {"labels": 0}
    by_box = _is_box_labels(labels)
    resolved, matched = (_resolve_boxes if by_box else _resolve_track_ids)(labels, frames)
    total = sum(len(v) for v in labels.values())
    return {f: m for f, m in resolved.items() if m}, {
        "keyed_by": "bbox" if by_box else "track_id",
        "labels": total,
        "matched": matched,
        "dropped": total - matched,
        **({"min_iou": MIN_IOU} if by_box else {}),
    }
