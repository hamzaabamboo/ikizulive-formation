from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .height_guard import LIMB_SEGMENTS, TORSO_SEGMENTS, expected_height_px, fit_perspective_height_model

MIN_COVER = 0.85
COVER_WEIGHT = 3.0
FINAL_SPEED_MARGIN = 0.97
SPEED_MARGIN = 0.95
VERIFY_LIMB_RATIO = 0.50
VERIFY_TORSO_RATIO = 0.70
LIMB_RATIO = 0.5
TORSO_RATIO = 0.7
FRONT_TOLERANCE_PX = 10.0
CLAIMED_COVER = 0.6
CLAIM_MAX_PX = 140.0
MAX_SPEED_MPS = 4.5
POSITION_NOISE_M = 0.5
GRID_STEP_M = 0.25
GRID_RADIUS_M = 3.0
INFEASIBLE = 1e6
DEVIATION_WEIGHT = 0.5
ACCEL_WEIGHT = 40.0
ENDPOINT_WEIGHT = 1e4
KEY_STRIDE = 5
REFINE_ROUNDS = 2
CLAMP_ROUNDS = 400
CLAMP_MARGIN = 0.98
CLAIM_MAX_SHIFT_M = 0.8
MAX_ROUNDS = 4
CLAIM_STEP_NOISE_M = 0.15
ANKLES = (15, 16)
ANKLE_CONF = 0.3


def _cover(box, others) -> float:
    best = 0.0
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    for o in others:
        if o[3] < box[3] - FRONT_TOLERANCE_PX:
            continue
        ix = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
        iy = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
        best = max(best, ix * iy / area)
    return best


def _overlap_any(box, others) -> float:
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for o in others:
        ix = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
        iy = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
        best = max(best, ix * iy / area)
    return best


def _foot(det, hmodel: tuple[float, float]) -> tuple[float, float]:
    kps = det.get("keypoints") or []
    ankles = [kps[i] for i in ANKLES if i < len(kps) and len(kps[i]) > 2 and kps[i][2] >= ANKLE_CONF]
    x0, y0, x1, y1 = det["bbox"]
    if ankles:
        return float(np.mean([a[0] for a in ankles])), float(max(a[1] for a in ankles))
    slope, icept = hmodel
    foot_v = (y0 + icept) / max(1e-3, 1.0 - slope)
    return (x0 + x1) / 2.0, float(max(y1, foot_v))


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


def _height_model(doc: dict) -> tuple[float, float]:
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


def _visible_boxes(frame: dict, skip_member: str | None = None) -> list:
    return [d["bbox"] for d in frame["dancers"] if d.get("visible") is not False and not d.get("occluded") and d["member_id"] != skip_member]


def _clean_keypoints(kps, expected_h: float):
    if not kps:
        return kps
    out = [list(p) for p in kps]
    for segs, ratio in ((LIMB_SEGMENTS, LIMB_RATIO), (TORSO_SEGMENTS, TORSO_RATIO)):
        for a, b in segs:
            pa, pb = out[a], out[b]
            if len(pa) > 2 and len(pb) > 2 and pa[2] >= 0.25 and pb[2] >= 0.25:
                if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) > ratio * expected_h:
                    pa[2] = pb[2] = 0.0
    return out


def claim_unassigned(doc: dict, raw_frames: list, proj: Projector, fps: float) -> int:
    claimed = 0
    hmodel = _height_model(doc)
    frames = doc["frames"]
    for i, frame in enumerate(frames):
        if i >= len(raw_frames):
            break
        hidden = [d for d in frame["dancers"] if d.get("visible") is not False and d.get("occluded")]
        if not hidden:
            continue
        dets = raw_frames[i].get("detections", raw_frames[i].get("dancers", [])) + raw_frames[i].get("extra_detections", [])
        vis = _visible_boxes(frame)
        free = [r for r in dets if _overlap_any(r["bbox"], vis) < CLAIMED_COVER]
        if not free:
            continue
        cost = np.full((len(hidden), len(free)), INFEASIBLE)
        for a, d in enumerate(hidden):
            fu = np.array(d["foot_uv"], float)
            for k, r in enumerate(free):
                dist = float(np.hypot(*(np.array(_foot(r, hmodel)) - fu)))
                if dist <= CLAIM_MAX_PX:
                    cost[a, k] = dist
        rows, cols = linear_sum_assignment(cost)
        for a, k in zip(rows, cols):
            if cost[a, k] >= INFEASIBLE:
                continue
            d, r = hidden[a], free[k]
            foot = _foot(r, hmodel)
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


def _feasible(frame: dict, member: str, cand_xy: np.ndarray, proj: Projector, hmodel, width_ratio: float, size) -> tuple[np.ndarray, np.ndarray]:
    uv = proj.image(cand_xy)
    vis = _visible_boxes(frame, member)
    out = np.zeros(len(cand_xy), bool)
    cover = np.ones(len(cand_xy))
    for k, (u, v) in enumerate(uv):
        h = max(60.0, hmodel[0] * v + hmodel[1])
        box = (u - h * width_ratio / 2, v - h, u + h * width_ratio / 2, v)
        offscreen = box[2] < 0 or box[0] > size[0] or box[3] < 0 or box[1] > size[1]
        c = 1.0 if offscreen else _cover(box, vis)
        cover[k] = c
        out[k] = c >= MIN_COVER
    return out, cover


def place_hidden_behind(doc: dict, proj: Projector, fps: float) -> dict:
    size = (doc["video"]["width"], doc["video"]["height"])
    hmodel = _height_model(doc)
    axis = np.arange(-GRID_RADIUS_M, GRID_RADIUS_M + 1e-9, GRID_STEP_M)
    offsets = np.array([(dx, dy) for dx in axis for dy in axis])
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
                feas, cover = _feasible(doc["frames"][a + i], member, cand, proj, hmodel, width_ratio, size)
                if not feas.any():
                    stats["infeasible_frames"] += 1
                    feas[:] = True
                unary[ki] = np.where(feas, DEVIATION_WEIGHT * (offsets**2).sum(1) + COVER_WEIGHT * (1.0 - cover), INFEASIBLE)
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
                if o is None or o.get("visible") is False:
                    continue
                if np.hypot(o["x"] - d["x"], o["y"] - d["y"]) > MAX_SPEED_MPS / fps + CLAIM_STEP_NOISE_M:
                    d["occluded"] = True
                    d["claimed"] = False
                    reverted += 1
                    break
    return reverted


def _member_track(doc: dict, member: str) -> list:
    return [next((x for x in f["dancers"] if x["member_id"] == member), None) for f in doc["frames"]]


def _clamp_step(prev: np.ndarray, cur: np.ndarray, max_step: float) -> np.ndarray:
    step = cur - prev
    dist = float(np.hypot(*step))
    return cur if dist <= max_step else prev + step * (max_step / dist)


def enforce_speed(doc: dict, proj: Projector, fps: float) -> dict:
    max_step = SPEED_MARGIN * MAX_SPEED_MPS / fps
    hmodel = _height_model(doc)
    reverted = clamped = 0
    for member in sorted({d["member_id"] for f in doc["frames"] for d in f["dancers"]}):
        track = _member_track(doc, member)
        changed = True
        while changed:
            changed = False
            for i, d in enumerate(track):
                if d is None or not d.get("claimed") or d.get("occluded"):
                    continue
                for j in (i - 1, i + 1):
                    o = track[j] if 0 <= j < len(track) else None
                    if o is None or o.get("visible") is False or o.get("occluded"):
                        continue
                    if np.hypot(o["x"] - d["x"], o["y"] - d["y"]) > max_step:
                        d["occluded"], d["claimed"], changed = True, False, True
                        reverted += 1
                        break
        changed = True
        while changed:
            changed = False
            last_seen = None
            for i, d in enumerate(track):
                if d is None or d.get("visible") is False:
                    last_seen = None
                    continue
                if d.get("occluded"):
                    continue
                if last_seen is not None and i - last_seen > 1:
                    p, q = track[last_seen], d
                    if np.hypot(q["x"] - p["x"], q["y"] - p["y"]) > (i - last_seen) * max_step:
                        bad = q if q.get("claimed") else p if p.get("claimed") else None
                        if bad is not None:
                            bad["occluded"], bad["claimed"], changed = True, False, True
                            reverted += 1
                            break
                last_seen = i
        hidden = [d is not None and d.get("visible") is not False and d.get("occluded") for d in track]
        pos = [np.array([d["x"], d["y"]], float) if d is not None and d.get("visible") is not False else None for d in track]
        for _ in range(CLAMP_ROUNDS):
            moved = 0
            for order in (range(len(track)), range(len(track) - 1, -1, -1)):
                prev = None
                for i in order:
                    if pos[i] is None:
                        prev = None
                        continue
                    if hidden[i] and prev is not None:
                        new = _clamp_step(prev, pos[i], max_step * CLAMP_MARGIN)
                        if not np.allclose(new, pos[i], atol=1e-6):
                            pos[i] = new
                            moved += 1
                    prev = pos[i]
            clamped += moved
            if moved == 0:
                break
        for i, d in enumerate(track):
            if not hidden[i]:
                continue
            q = proj.image(pos[i])[0]
            h = max(60.0, hmodel[0] * q[1] + hmodel[1])
            w = (d["bbox"][2] - d["bbox"][0]) / max(1.0, d["bbox"][3] - d["bbox"][1])
            d.update(
                x=round(float(pos[i][0]), 3),
                y=round(float(pos[i][1]), 3),
                raw_x=round(float(pos[i][0]), 3),
                raw_y=round(float(pos[i][1]), 3),
                foot_uv=[float(q[0]), float(q[1])],
                bbox=[float(q[0] - h * w / 2), float(q[1] - h), float(q[0] + h * w / 2), float(q[1])],
            )
    return {"speed_reverted": reverted, "speed_clamped": clamped}


def _verify_height(kps, model) -> float:
    sh = [p[1] for p in (kps[5], kps[6]) if p[2] >= 0.30]
    hp = [p[1] for p in (kps[11], kps[12]) if p[2] >= 0.30]
    if model is not None and sh:
        return expected_height_px(sum(sh) / len(sh), (sum(hp) / len(hp)) if hp else None, model)
    if len(sh) == 2 and len(hp) == 2:
        th = sum(hp) / 2.0 - sum(sh) / 2.0
        return max(80.0, min(420.0, 2.29 * th + 14.0)) if th >= 25.0 else 220.0
    return 220.0


def clean_all_keypoints(doc: dict, raw_frames: list) -> int:
    model = fit_perspective_height_model(raw_frames)
    cleaned = 0
    for frame in doc["frames"]:
        for d in frame["dancers"]:
            if d.get("visible") is False or not d.get("keypoints") or len(d["keypoints"]) < 17:
                continue
            if d.get("occluded"):
                d["keypoints"] = [[p[0], p[1], 0.0] for p in d["keypoints"]]
                continue
            kps = [list(p) for p in d["keypoints"]]
            for _ in range(4):
                eh = _verify_height(kps, model)
                changed = False
                for segs, ratio in ((LIMB_SEGMENTS, VERIFY_LIMB_RATIO), (TORSO_SEGMENTS, VERIFY_TORSO_RATIO)):
                    for a, b in segs:
                        pa, pb = kps[a], kps[b]
                        if pa[2] >= 0.25 and pb[2] >= 0.25 and np.hypot(pa[0] - pb[0], pa[1] - pb[1]) > ratio * eh:
                            pa[2] = pb[2] = 0.0
                            cleaned += 1
                            changed = True
                if not changed:
                    break
            d["keypoints"] = kps
    return cleaned


def final_speed_clamp(doc: dict, fps: float) -> int:
    max_step = FINAL_SPEED_MARGIN * MAX_SPEED_MPS / fps
    moved = 0
    for member in sorted({d["member_id"] for f in doc["frames"] for d in f["dancers"]}):
        track = _member_track(doc, member)
        for _ in range(CLAMP_ROUNDS):
            step_moves = 0
            for order in (range(len(track)), range(len(track) - 1, -1, -1)):
                prev = None
                for i in order:
                    d = track[i]
                    if d is None or d.get("visible") is False:
                        prev = None
                        continue
                    cur = np.array([d["x"], d["y"]], float)
                    if prev is not None:
                        new = _clamp_step(prev, cur, max_step)
                        if not np.allclose(new, cur, atol=1e-6):
                            d["x"], d["y"] = round(float(new[0]), 4), round(float(new[1]), 4)
                            cur = new
                            step_moves += 1
                    prev = cur
            moved += step_moves
            if step_moves == 0:
                break
    return moved


def fix_document(doc: dict, raw_frames: list, homography: dict) -> dict:
    proj = Projector(homography["image_points"], homography["stage_points"])
    fps = float(doc["video"]["fps"])
    claimed = claim_unassigned(doc, raw_frames, proj, fps)
    reverted = 0
    placed: dict = {}
    for _ in range(MAX_ROUNDS):
        placed = place_hidden_behind(doc, proj, fps)
        step = revert_jumping_claims(doc, fps)
        reverted += step
        if step == 0:
            break
    speed = enforce_speed(doc, proj, fps)
    for _ in range(REFINE_ROUNDS):
        placed = place_hidden_behind(doc, proj, fps)
        speed = enforce_speed(doc, proj, fps)
    limbs = clean_all_keypoints(doc, raw_frames)
    final = final_speed_clamp(doc, fps)
    return {"claimed": claimed, "reverted": reverted, **placed, **speed, "keypoints_cleaned": limbs, "final_speed_moves": final}
