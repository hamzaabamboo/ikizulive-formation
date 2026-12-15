from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .height_guard import HeightModel, fit_perspective_height_model, guard_detection_foot
from .occlusion_geometry import INFEASIBLE, MAX_SPEED_MPS, Projector, height_model, iou, overlap_any

CLAIMED_COVER = 0.6
DUP_IOU = 0.5
DUP_HEAD_RATIO = 0.1
HEAD = (0, 1, 2, 3, 4)
HEAD_CONF = 0.3
CLAIM_MAX_PX = 140.0
CLAIM_MAX_SHIFT_M = 0.8
CLAIM_STEP_NOISE_M = 0.15
POSITION_NOISE_M = 0.5
ANKLES = (15, 16)
ANKLE_CONF = 0.3


def _head(kps):
    pts = [kps[i] for i in HEAD if kps and i < len(kps) and len(kps[i]) > 2 and kps[i][2] >= HEAD_CONF]
    if not pts:
        return None
    return np.mean([[p[0], p[1]] for p in pts], axis=0)


def _duplicates_visible(det, visible: list) -> bool:
    head = _head(det.get("keypoints"))
    for v in visible:
        box = v["bbox"]
        if iou(det["bbox"], box) >= DUP_IOU:
            return True
        if overlap_any(det["bbox"], [box]) < CLAIMED_COVER:
            continue
        other = _head(v.get("keypoints"))
        if head is None or other is None:
            return True
        if np.hypot(*(head - other)) < DUP_HEAD_RATIO * (box[3] - box[1]):
            return True
    return False


def _foot(det, hmodel: tuple[float, float], joint_model: HeightModel | None = None) -> tuple[float, float]:
    kps = det.get("keypoints") or []
    ankles = [kps[i] for i in ANKLES if i < len(kps) and len(kps[i]) > 2 and kps[i][2] >= ANKLE_CONF]
    x0, y0, x1, y1 = det["bbox"]
    if ankles:
        return float(np.mean([a[0] for a in ankles])), float(max(a[1] for a in ankles))
    if joint_model is not None and kps:
        guarded = guard_detection_foot(det, joint_model)
        if guarded is not None:
            return float(guarded[0]), float(guarded[1])
    slope, icept = hmodel
    foot_v = (y0 + icept) / max(1e-3, 1.0 - slope)
    return (x0 + x1) / 2.0, float(max(y1, foot_v))


def claim_unassigned(doc: dict, raw_frames: list, proj: Projector, fps: float) -> int:
    claimed = 0
    hmodel = height_model(doc)
    joint_model = fit_perspective_height_model(raw_frames)
    frames = doc["frames"]
    for i, frame in enumerate(frames):
        if i >= len(raw_frames):
            break
        hidden = [d for d in frame["dancers"] if d.get("visible") is not False and d.get("occluded")]
        if not hidden:
            continue
        dets = raw_frames[i].get("detections", raw_frames[i].get("dancers", [])) + raw_frames[i].get("extra_detections", [])
        visible = [d for d in frame["dancers"] if d.get("visible") is not False and not d.get("occluded")]
        free = [r for r in dets if not _duplicates_visible(r, visible)]
        if not free:
            continue
        cost = np.full((len(hidden), len(free)), INFEASIBLE)
        for a, d in enumerate(hidden):
            fu = np.array(d["foot_uv"], float)
            for k, r in enumerate(free):
                dist = float(np.hypot(*(np.array(_foot(r, hmodel, joint_model)) - fu)))
                if dist <= CLAIM_MAX_PX:
                    cost[a, k] = dist
        rows, cols = linear_sum_assignment(cost)
        for a, k in zip(rows, cols):
            if cost[a, k] >= INFEASIBLE:
                continue
            d, r = hidden[a], free[k]
            foot = _foot(r, hmodel, joint_model)
            xy = proj.stage(np.array(foot))[0]
            if np.hypot(xy[0] - d["x"], xy[1] - d["y"]) > CLAIM_MAX_SHIFT_M:
                continue
            if not _speed_ok(frames, i, d["member_id"], xy, fps):
                continue
            d.update(
                occluded=False,
                partial=True,
                bbox=[float(v) for v in r["bbox"]],
                foot_uv=[float(v) for v in foot],
                claimed=True,
                keypoints=r.get("keypoints", d.get("keypoints")),
                x=round(float(xy[0]), 3),
                y=round(float(xy[1]), 3),
                raw_x=round(float(xy[0]), 3),
                raw_y=round(float(xy[1]), 3),
            )
            claimed += 1
    return claimed


def _speed_ok(frames: list, i: int, member: str, xy: np.ndarray, fps: float) -> bool:
    for j in (i - 1, i + 1):
        if 0 <= j < len(frames):
            other = next((d for d in frames[j]["dancers"] if d["member_id"] == member), None)
            if other is None or other.get("visible") is False:
                continue
            if np.hypot(other["x"] - xy[0], other["y"] - xy[1]) > MAX_SPEED_MPS / fps + POSITION_NOISE_M:
                return False
    return True


def revert_jumping_claims(doc: dict, fps: float) -> int:
    reverted = 0
    frames = doc["frames"]
    for i, frame in enumerate(frames):
        for d in frame["dancers"]:
            if not d.get("claimed") or d.get("occluded"):
                continue
            for j in (i - 1, i + 1):
                if not 0 <= j < len(frames):
                    continue
                o = next((x for x in frames[j]["dancers"] if x["member_id"] == d["member_id"]), None)
                if o is None or o.get("visible") is False or o.get("occluded"):
                    continue
                if np.hypot(o["x"] - d["x"], o["y"] - d["y"]) > MAX_SPEED_MPS / fps + CLAIM_STEP_NOISE_M:
                    d["occluded"] = True
                    d["claimed"] = False
                    reverted += 1
                    break
    return reverted
