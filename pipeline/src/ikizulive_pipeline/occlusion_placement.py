from __future__ import annotations

import numpy as np

from .occlusion_geometry import INFEASIBLE, MAX_SPEED_MPS, Projector, cover_fraction, height_model, visible_boxes

MIN_COVER = 0.85
COVER_WEIGHT = 3.0
GRID_STEP_M = 0.25
GRID_RADIUS_M = 3.0
DEVIATION_WEIGHT = 0.5
ACCEL_WEIGHT = 40.0
ENDPOINT_WEIGHT = 1e4
KEY_STRIDE = 5


def _runs(doc: dict, member: str) -> list[tuple[int, int]]:
    runs, start = [], None
    frames = doc["frames"]
    for i in range(len(frames) + 1):
        d = next((x for x in frames[i]["dancers"] if x["member_id"] == member), None) if i < len(frames) else None
        hidden = d is not None and d.get("visible") is not False and d.get("occluded")
        if hidden and start is None:
            start = i
        if not hidden and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def _feasible(frame: dict, member: str, cand_xy: np.ndarray, proj: Projector, hmodel, width_ratio: float, size, exits: bool) -> tuple[np.ndarray, np.ndarray]:
    uv = proj.image(cand_xy)
    vis = visible_boxes(frame, member)
    out = np.zeros(len(cand_xy), bool)
    cover = np.ones(len(cand_xy))
    for k, (u, v) in enumerate(uv):
        h = max(60.0, hmodel[0] * v + hmodel[1])
        box = (u - h * width_ratio / 2, v - h, u + h * width_ratio / 2, v)
        offscreen = exits and (box[2] < 0 or box[0] > size[0] or box[3] < 0 or box[1] > size[1])
        c = 1.0 if offscreen else cover_fraction(box, vis)
        cover[k] = c
        out[k] = c >= MIN_COVER
    return out, cover


def place_hidden_behind(doc: dict, proj: Projector, fps: float, reach: tuple[float, float] = (GRID_RADIUS_M, GRID_RADIUS_M),
                        deviation: tuple[float, float] = (DEVIATION_WEIGHT, DEVIATION_WEIGHT), edge_frames: int = 0, exits: bool = True) -> dict:
    size = (doc["video"]["width"], doc["video"]["height"])
    hmodel = height_model(doc)
    axis = np.arange(-GRID_RADIUS_M, GRID_RADIUS_M + 1e-9, GRID_STEP_M)
    offsets = np.array([(dx, dy) for dx in axis for dy in axis if abs(dx) <= reach[0] and abs(dy) <= reach[1]])
    cost = (offsets ** 2 * deviation).sum(1)
    stats = {"runs": 0, "frames": 0, "infeasible_frames": 0}
    members = sorted({d["member_id"] for f in doc["frames"] for d in f["dancers"]})
    for member in members:
        for a, b in _runs(doc, member):
            items = [next(x for x in doc["frames"][i]["dancers"] if x["member_id"] == member) for i in range(a, b + 1)]
            base = np.array([[d["x"], d["y"]] for d in items])
            widths = [(d["bbox"][2] - d["bbox"][0]) / max(1.0, d["bbox"][3] - d["bbox"][1]) for d in items]
            width_ratio = float(np.clip(np.median(widths), 0.25, 0.6))
            n, k = len(items), len(offsets)
            keys = sorted(set(range(0, n, KEY_STRIDE)) | {n - 1})
            unary = np.zeros((len(keys), k))
            for ki, i in enumerate(keys):
                cand = base[i] + offsets
                feas, cover = _feasible(doc["frames"][a + i], member, cand, proj, hmodel, width_ratio, size, exits)
                if not feas.any():
                    stats["infeasible_frames"] += 1
                    feas[:] = True
                room = min(1.0, (i + 1) / edge_frames, (n - i) / edge_frames) if edge_frames else 1.0
                feas &= (np.abs(offsets) <= np.array(reach) * room + 1e-9).all(1)
                if not feas.any():
                    feas = (offsets == 0).all(1)
                unary[ki] = np.where(feas, cost + COVER_WEIGHT * (1.0 - cover), INFEASIBLE)
            start_xy = _anchor(doc, a - 1, member)
            end_xy = _anchor(doc, b + 1, member)
            dts = np.array([1.0 / fps] + [(keys[j] - keys[j - 1]) / fps for j in range(1, len(keys))])
            path = _viterbi(unary, base[keys], offsets, dts, start_xy, end_xy, 1.0 / fps)
            key_off = offsets[path]
            full_off = np.stack([np.interp(np.arange(n), keys, key_off[:, c]) for c in (0, 1)], axis=1)
            xy = base + full_off
            uv = proj.image(xy)
            for d, p, q in zip(items, xy, uv):
                h = max(60.0, hmodel[0] * q[1] + hmodel[1])
                d.update(
                    x=round(float(p[0]), 3),
                    y=round(float(p[1]), 3),
                    raw_x=round(float(p[0]), 3),
                    raw_y=round(float(p[1]), 3),
                    foot_uv=[float(q[0]), float(q[1])],
                    bbox=[float(q[0] - h * width_ratio / 2), float(q[1] - h), float(q[0] + h * width_ratio / 2), float(q[1])],
                )
            stats["runs"] += 1
            stats["frames"] += n
    return stats


def _anchor(doc: dict, i: int, member: str):
    if not 0 <= i < len(doc["frames"]):
        return None
    d = next((x for x in doc["frames"][i]["dancers"] if x["member_id"] == member), None)
    if d is None or d.get("visible") is False or d.get("occluded"):
        return None
    return np.array([d["x"], d["y"]], float)


def _endpoint_penalty(points: np.ndarray, anchor, dt: float) -> np.ndarray:
    if anchor is None:
        return np.zeros(len(points))
    speed = np.hypot(*(points - anchor).T) / dt
    return ENDPOINT_WEIGHT * np.maximum(0.0, speed - MAX_SPEED_MPS) ** 2


def _viterbi(unary: np.ndarray, base: np.ndarray, offsets: np.ndarray, dts: np.ndarray, start_xy=None, end_xy=None, edge_dt: float = 1 / 30) -> np.ndarray:
    n, k = unary.shape
    cost = unary[0] + _endpoint_penalty(base[0] + offsets, start_xy, edge_dt)
    back = np.zeros((n, k), np.int32)
    delta = np.hypot(offsets[:, None, 0] - offsets[None, :, 0], offsets[:, None, 1] - offsets[None, :, 1])
    for i in range(1, n):
        move = (base[i] + offsets)[None, :, :] - (base[i - 1] + offsets)[:, None, :]
        speed = np.hypot(move[..., 0], move[..., 1]) / dts[i]
        trans = np.where(speed > MAX_SPEED_MPS, INFEASIBLE, 0.0) + ACCEL_WEIGHT * delta**2
        total = cost[:, None] + trans
        back[i] = total.argmin(0)
        cost = total.min(0) + unary[i]
    cost = cost + _endpoint_penalty(base[-1] + offsets, end_xy, edge_dt)
    path = np.zeros(n, np.int32)
    path[-1] = int(cost.argmin())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path
