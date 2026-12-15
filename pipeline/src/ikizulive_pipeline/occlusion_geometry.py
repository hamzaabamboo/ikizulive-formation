from __future__ import annotations

import numpy as np

MAX_SPEED_MPS = 4.5
INFEASIBLE = 1e6
FRONT_TOLERANCE_PX = 10.0


def cover_fraction(box, others) -> float:
    best = 0.0
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    for o in others:
        if o[3] < box[3] - FRONT_TOLERANCE_PX:
            continue
        ix = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
        iy = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
        best = max(best, ix * iy / area)
    return best


def overlap_any(box, others) -> float:
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for o in others:
        ix = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
        iy = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
        best = max(best, ix * iy / area)
    return best


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Projector:
    def __init__(self, image_points, stage_points):
        import cv2

        self.to_stage = cv2.getPerspectiveTransform(np.float32(image_points), np.float32(stage_points))
        self.to_image = np.linalg.inv(self.to_stage)

    @staticmethod
    def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
        h = np.c_[pts, np.ones(len(pts))] @ m.T
        return h[:, :2] / h[:, 2:3]

    def stage(self, uv: np.ndarray) -> np.ndarray:
        return self._apply(self.to_stage, np.atleast_2d(uv))

    def image(self, xy: np.ndarray) -> np.ndarray:
        return self._apply(self.to_image, np.atleast_2d(xy))


def height_model(doc: dict) -> tuple[float, float]:
    v, h = [], []
    for f in doc["frames"]:
        for d in f["dancers"]:
            if d.get("visible") is False or d.get("occluded"):
                continue
            b = d["bbox"]
            v.append(b[3])
            h.append(b[3] - b[1])
    if len(v) < 10:
        return 0.0, 300.0
    slope, icept = np.polyfit(v, h, 1)
    return float(slope), float(icept)


def visible_boxes(frame: dict, skip_member: str | None = None) -> list:
    return [d["bbox"] for d in frame["dancers"] if d.get("visible") is not False and not d.get("occluded") and d["member_id"] != skip_member]


def member_track(doc: dict, member: str) -> list:
    return [next((x for x in f["dancers"] if x["member_id"] == member), None) for f in doc["frames"]]


def clamp_step(prev: np.ndarray, cur: np.ndarray, max_step: float) -> np.ndarray:
    step = cur - prev
    dist = float(np.hypot(*step))
    return cur if dist <= max_step else prev + step * (max_step / dist)
