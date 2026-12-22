import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src.ikizulive_pipeline.occlusion_geometry import Projector, iou

TORSO = (5, 6, 12, 11)
CHECK_STRIDE = 40
BASE_RADIUS_M = 0.5
DRIFT_MPS = 0.9
MAX_RADIUS_M = 1.8
TORSO_HEIGHT_M = 1.08


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack where each hidden member should be, for the bib colour search")
    parser.add_argument("source", type=Path, help="data/output, for the calibration")
    parser.add_argument("viewer", type=Path, help="directory with viewer dumps of the refined songs")
    parser.add_argument("out", type=Path)
    parser.add_argument("songs", nargs="+")
    args = parser.parse_args()
    for song in args.songs:
        doc = json.loads((args.viewer / f"{song}.json").read_bytes())
        calibration = json.loads((args.source / song / "homography.json").read_bytes())
        projector = Projector(calibration["image_points"], calibration["stage_points"])
        members = [m["id"] for m in doc["roster"]]
        fps = doc["fps"]
        rows = [{d[0]: d for d in frame} for frame in doc["frames"]]
        frames = [{"seen": [], "hidden": [], "check": []} for _ in rows]
        t = np.arange(len(rows))
        for column, member in enumerate(members):
            seen = np.array([member in r and not r[member][1] for r in rows])
            index = np.flatnonzero(seen)
            stage = np.array([rows[i][member][2:4] for i in index], float)
            path = np.stack([np.interp(t, index, stage[:, axis]) for axis in range(2)], axis=1)
            slot = np.searchsorted(index, t)
            away = np.minimum(np.abs(t - index[np.clip(slot - 1, 0, len(index) - 1)]), np.abs(t - index[np.clip(slot, 0, len(index) - 1)]))
            ground = projector.image(path)
            scale = np.linalg.norm(projector.image(path + [0.5, 0]) - projector.image(path - [0.5, 0]), axis=1)
            for i, row in enumerate(rows):
                if member not in row:
                    continue
                size = round(float(scale[i]), 1)
                if not seen[i]:
                    radius = min(MAX_RADIUS_M, BASE_RADIUS_M + DRIFT_MPS * away[i] / fps) * scale[i]
                    frames[i]["hidden"].append([column, round(float(ground[i, 0]), 1), round(float(ground[i, 1] - TORSO_HEIGHT_M * scale[i]), 1),
                                                round(float(radius), 1), size])
                    continue
                dancer = row[member]
                points = dancer[6]
                quad = [points[j][:2] for j in TORSO]
                clear = all(points[j][2] >= 0.6 for j in TORSO) and all(
                    o is dancer or o[1] or iou(o[4], dancer[4]) < 0.05 for o in row.values())
                frames[i]["seen"].append([column, quad, clear, [p[:2] for p in points], size])
                if i % CHECK_STRIDE == column * 4 and all(points[j][2] >= 0.6 for j in TORSO):
                    frames[i]["check"].append([column, *np.mean(quad, axis=0).round(1).tolist(), size, size])
        payload = json.dumps({"members": members, "frames": frames}, separators=(",", ":")).encode()
        (args.out / f"{song}.search.json.gz").write_bytes(gzip.compress(payload, 1))
        print(song, sum(len(f["hidden"]) for f in frames), "hidden", sum(len(f["check"]) for f in frames), "checks", flush=True)


if __name__ == "__main__":
    main()
