from __future__ import annotations

import numpy as np

from .occlusion_geometry import MAX_SPEED_MPS, Projector, clamp_step, height_model, member_track

SPEED_MARGIN = 0.95
FINAL_SPEED_MARGIN = 0.97
CLAMP_ROUNDS = 400
CLAMP_MARGIN = 0.98
CLAIM_JITTER_M = 0.15


def enforce_speed(doc: dict, proj: Projector, fps: float) -> dict:
    max_step = SPEED_MARGIN * MAX_SPEED_MPS / fps
    hmodel = height_model(doc)
    reverted = clamped = 0
    for member in sorted({d["member_id"] for f in doc["frames"] for d in f["dancers"]}):
        track = member_track(doc, member)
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
                    if np.hypot(o["x"] - d["x"], o["y"] - d["y"]) > max_step + CLAIM_JITTER_M:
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
                    if np.hypot(q["x"] - p["x"], q["y"] - p["y"]) > (i - last_seen) * max_step + CLAIM_JITTER_M:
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
                        new = clamp_step(prev, pos[i], max_step * CLAMP_MARGIN)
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


def final_speed_clamp(doc: dict, fps: float) -> int:
    max_step = FINAL_SPEED_MARGIN * MAX_SPEED_MPS / fps
    moved = 0
    for member in sorted({d["member_id"] for f in doc["frames"] for d in f["dancers"]}):
        track = member_track(doc, member)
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
                        new = clamp_step(prev, cur, max_step)
                        if not np.allclose(new, cur, atol=1e-6):
                            d["x"], d["y"] = round(float(new[0]), 4), round(float(new[1]), 4)
                            cur = new
                            step_moves += 1
                    prev = cur
            moved += step_moves
            if step_moves == 0:
                break
    return moved
