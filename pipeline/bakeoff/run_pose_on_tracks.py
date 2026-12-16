from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
from rtmlib import RTMPose

POSE_MODEL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip"
POSE_INPUT = (288, 384)


def load_boxes(path: Path) -> dict[int, list[tuple[int, list[float]]]]:
    frames: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        f, tid, x, y, w, h = (float(v) for v in line.split(",")[:6])
        frames[int(f)].append((int(tid), [x, y, x + w, y + h]))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    pose = RTMPose(onnx_model=POSE_MODEL, model_input_size=POSE_INPUT, backend="onnxruntime", device="cuda")
    for model in args.models:
        for track_file in sorted((args.results / model).glob("*.txt")):
            seq = track_file.stem
            started = time.time()
            out: dict[int, list] = {}
            for frame, people in sorted(load_boxes(track_file).items()):
                img = cv2.imread(str(args.data / seq / "img1" / f"{frame:08d}.jpg"))
                kpts, scores = pose(img, bboxes=[box for _, box in people])
                out[frame] = [
                    {"id": tid, "kp": [[round(float(x), 1), round(float(y), 1), round(float(s), 3)] for (x, y), s in zip(kp, sc)]}
                    for (tid, _), kp, sc in zip(people, kpts, scores)
                ]
            (args.results / model / f"{seq}.kpts.json").write_text(json.dumps(out))
            print(f"{model} {seq} {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
