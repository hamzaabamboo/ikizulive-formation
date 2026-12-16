from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ikizulive_pipeline.label_remap import load_keyframe_labels
from ikizulive_pipeline.paths import REFERENCE_KEYFRAMES_PATH

MAX_FOOT_PX = 60.0


def foot_of(bbox: list[float]) -> np.ndarray:
    return np.array([(bbox[0] + bbox[2]) / 2.0, bbox[3]])


def score_frame(labels: dict[str, list[float]], dancers: list[dict]) -> dict:
    visible = [d for d in dancers if d.get("visible") and d.get("bbox")]
    members = list(labels)
    if not visible:
        return {"correct": 0, "wrong": [], "unmatched": members}
    dist = np.array([[np.linalg.norm(foot_of(labels[m]) - foot_of(d["bbox"])) for d in visible] for m in members])
    rows, cols = linear_sum_assignment(dist)
    correct, wrong, matched = 0, [], set()
    for r, c in zip(rows, cols):
        if dist[r, c] > MAX_FOOT_PX:
            continue
        matched.add(members[r])
        if visible[c]["member_id"] == members[r]:
            correct += 1
        else:
            wrong.append(f"{members[r]} labelled as {visible[c]['member_id']}")
    return {"correct": correct, "wrong": wrong, "unmatched": [m for m in members if m not in matched]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a formation's member identities against the hand-labelled PV9 keyframes")
    parser.add_argument("formation", type=Path)
    parser.add_argument("--labels", type=Path, default=REFERENCE_KEYFRAMES_PATH)
    args = parser.parse_args()
    labels = load_keyframe_labels(args.labels)
    frames = json.loads(args.formation.read_text())["frames"]
    per_frame = {str(f): score_frame(members, frames[f]["dancers"]) for f, members in labels.items()}
    total = sum(len(m) for m in labels.values())
    correct = sum(r["correct"] for r in per_frame.values())
    print(json.dumps({"formation": str(args.formation), "correct": correct, "labels": total, "frames": per_frame}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
