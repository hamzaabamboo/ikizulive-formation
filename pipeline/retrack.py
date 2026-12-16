from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace

from track_features import TRACKER_CONFIG


def retrack(raw: dict) -> dict:
    tracker = BOTSORT(IterableSimpleNamespace(**yaml.safe_load(TRACKER_CONFIG)))
    shape = (int(raw["video"]["height"]), int(raw["video"]["width"]))
    for frame in raw["frames"]:
        dets = frame["detections"] + frame.get("extra_detections", [])
        for det in dets:
            if "mhmr2_track_id" not in det and "track_id" in det:
                det["mhmr2_track_id"] = det.pop("track_id")
            det.pop("track_id", None)
        data = np.array([[*d["bbox"], d["confidence"], 0.0] for d in dets], dtype=np.float32).reshape(-1, 6)
        tracked = tracker.update(Boxes(data, shape)) if len(dets) else np.empty((0, 8))
        ids = {int(row[7]): int(row[4]) for row in tracked}
        frame["detections"] = [{"track_id": ids[i], **d} for i, d in enumerate(dets) if i in ids]
        frame["extra_detections"] = [d for i, d in enumerate(dets) if i not in ids]
    raw["video"]["identity_links"] = "botsort"
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-link Multi-HMR 2 detections into tracklets with the pipeline's BoT-SORT settings")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = retrack(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(raw, separators=(",", ":")))
    kept = sum(len(f["detections"]) for f in raw["frames"])
    extra = sum(len(f["extra_detections"]) for f in raw["frames"])
    tracks = len({d["track_id"] for f in raw["frames"] for d in f["detections"]})
    print(json.dumps({"tracked_detections": kept, "untracked_detections": extra, "tracks": tracks}))


if __name__ == "__main__":
    main()
