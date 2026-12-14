from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ikizulive_pipeline.appearance_runs import load_prototypes
from ikizulive_pipeline.video_appearance import dancer_features, decode_frames

SLOTS = 10


def extract(doc: dict, video: Path, out: Path, prototypes_path: Path) -> None:
    width, height = doc["video"]["width"], doc["video"]["height"]
    prototypes = load_prototypes(prototypes_path)
    feats = np.full((len(doc["frames"]), SLOTS, 18), np.nan)
    for i, frame in enumerate(decode_frames(video, width, height)):
        if i >= len(doc["frames"]):
            break
        for d in doc["frames"][i]["dancers"]:
            if d.get("visible") and not d.get("occluded"):
                f = dancer_features(frame, np.array(d["keypoints"], dtype=float), prototypes)
                if f is not None:
                    feats[i, d["track_id"] - 1] = f
        if i % 1000 == 0:
            print("frame", i, flush=True)
    np.save(out, feats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("formation", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prototypes", type=Path, required=True)
    args = parser.parse_args()
    extract(json.loads(args.formation.read_text()), args.video, args.out, args.prototypes)
