from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ikizulive_pipeline.appearance import load_prototypes
from ikizulive_pipeline.paths import REFERENCE_PROTOTYPES_PATH
from track_features import extract_appearance

MATCH_PX = 40.0
MIN_TORSO_PX = 14.0
MAX_BIB_DISTANCE = 25.0
MIN_SECOND_GAP = 8.0


def visible(frame: dict) -> list[dict]:
    return [d for d in frame["dancers"] if d["visible"] and not d["occluded"] and d.get("bbox") and d.get("keypoints")]


def bib_vote(img: np.ndarray, dancer: dict, protos: list) -> str | None:
    kpts = dancer["keypoints"]
    if min(kpts[i][2] for i in (5, 6, 11, 12)) < 0.3 or abs(kpts[5][0] - kpts[6][0]) < MIN_TORSO_PX:
        return None
    bib, _, _ = extract_appearance(img, kpts, tuple(dancer["bbox"]))
    dist = sorted((float(np.linalg.norm(np.array(bib) - np.array(p.bib_lab))), p.member_id) for p in protos)
    if dist[0][0] > MAX_BIB_DISTANCE or dist[1][0] - dist[0][0] < MIN_SECOND_GAP:
        return None
    return dist[0][1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Where two formations name the same dancer differently, check which name the bib colour supports")
    parser.add_argument("video", type=Path)
    parser.add_argument("formation_a", type=Path)
    parser.add_argument("formation_b", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    protos, _, _ = load_prototypes(REFERENCE_PROTOTYPES_PATH)
    fa = json.loads(args.formation_a.read_text())["frames"]
    fb = json.loads(args.formation_b.read_text())["frames"]
    cap = cv2.VideoCapture(str(args.video))
    tally = {"a_right": 0, "b_right": 0, "neither": 0, "undecided": 0, "agree_checked": 0, "agree_right": 0}
    examples: dict[str, list[int]] = {"a_right": [], "b_right": []}
    for fidx in range(0, min(len(fa), len(fb)), args.stride):
        va, vb = visible(fa[fidx]), visible(fb[fidx])
        if not va or not vb:
            continue
        cost = np.array([[np.linalg.norm(np.array(x["foot_uv"]) - np.array(y["foot_uv"])) for y in vb] for x in va])
        rows, cols = linear_sum_assignment(cost)
        pairs = [(va[r], vb[c]) for r, c in zip(rows, cols) if cost[r, c] < MATCH_PX]
        if not pairs:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, img = cap.read()
        if not ok:
            break
        for da, db in pairs:
            vote = bib_vote(img, da, protos)
            if vote is None:
                tally["undecided"] += da["member_id"] != db["member_id"]
                continue
            if da["member_id"] == db["member_id"]:
                tally["agree_checked"] += 1
                tally["agree_right"] += vote == da["member_id"]
                continue
            key = "a_right" if vote == da["member_id"] else "b_right" if vote == db["member_id"] else "neither"
            tally[key] += 1
            if key in examples and len(examples[key]) < 20:
                examples[key].append(fidx)
    print(json.dumps({"a": str(args.formation_a), "b": str(args.formation_b), "stride": args.stride, **tally, "examples": examples}, indent=1))


if __name__ == "__main__":
    main()
