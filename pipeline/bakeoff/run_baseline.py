from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO, settings

TRACKER = """tracker_type: botsort
track_high_thresh: 0.15
track_low_thresh: 0.05
new_track_thresh: 0.15
track_buffer: 60
match_thresh: 0.8
fuse_score: True
gmc_method: none
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: False
model: auto
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings.update({"sync": False})
    args.out.mkdir(parents=True, exist_ok=True)
    tracker = args.out / "botsort.yaml"
    tracker.write_text(TRACKER)
    for seq in sorted(p for p in args.data.iterdir() if p.is_dir()):
        model = YOLO("yolo11x-pose.pt")
        started = time.time()
        lines, kpts = [], {}
        stream = model.track(str(seq / "img1"), imgsz=1280, conf=0.15, tracker=str(tracker), stream=True, verbose=False, half=True)
        for frame, res in enumerate(stream, start=1):
            if res.boxes is None or res.boxes.id is None:
                continue
            for box, tid, conf, kp in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(), res.boxes.conf.tolist(), res.keypoints.data.tolist()):
                x1, y1, x2, y2 = box
                lines.append(f"{frame},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1")
                kpts.setdefault(frame, []).append({"id": tid, "kp": [[round(v, 1) for v in p] for p in kp]})
        (args.out / f"{seq.name}.txt").write_text("\n".join(lines) + "\n")
        (args.out / f"{seq.name}.kpts.json").write_text(json.dumps(kpts))
        print(f"{seq.name} {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
