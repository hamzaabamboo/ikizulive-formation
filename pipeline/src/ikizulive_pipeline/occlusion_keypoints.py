from __future__ import annotations

import numpy as np

from .height_guard import LIMB_SEGMENTS, TORSO_SEGMENTS, expected_height_px, fit_perspective_height_model

VERIFY_LIMB_RATIO = 0.50
VERIFY_TORSO_RATIO = 0.70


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
