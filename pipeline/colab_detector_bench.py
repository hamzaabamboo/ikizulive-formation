from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CONFIGS = [
    {"name": "yolo11m_960_c25", "model": "yolo11m-pose.pt", "imgsz": 960, "conf": 0.25, "tiles": 1},
    {"name": "yolo11x_1280_c15", "model": "yolo11x-pose.pt", "imgsz": 1280, "conf": 0.15, "tiles": 1},
    {"name": "yolo26x_1280_c15", "model": "yolo26x-pose.pt", "imgsz": 1280, "conf": 0.15, "tiles": 1},
    {"name": "yolo11x_1280_c15_tiled3", "model": "yolo11x-pose.pt", "imgsz": 1280, "conf": 0.15, "tiles": 3},
]
TILE_OVERLAP = 0.25
NMS_IOU = 0.6
EDGE_PX = 4


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[dict], thr: float) -> list[dict]:
    kept: list[dict] = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        if all(iou(d["bbox"], k["bbox"]) < thr for k in kept):
            kept.append(d)
    return kept


def tile_spans(width: int, tiles: int) -> list[tuple[int, int]]:
    if tiles == 1:
        return [(0, width)]
    tile_w = width / (1 + (tiles - 1) * (1 - TILE_OVERLAP))
    step = tile_w * (1 - TILE_OVERLAP)
    return [(0, width)] + [(int(i * step), int(min(width, i * step + tile_w))) for i in range(tiles)]


def detect(model: YOLO, frame: np.ndarray, cfg: dict) -> list[dict]:
    width = frame.shape[1]
    out: list[dict] = []
    for x0, x1 in tile_spans(width, cfg["tiles"]):
        res = model.predict(frame[:, x0:x1], imgsz=cfg["imgsz"], conf=cfg["conf"], iou=0.6, verbose=False, half=True)[0]
        if res.boxes is None:
            continue
        for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            cut_left = x0 > 0 and box[0] < EDGE_PX
            cut_right = x1 < width and box[2] > x1 - x0 - EDGE_PX
            if cut_left or cut_right:
                continue
            out.append({"bbox": [float(box[0] + x0), float(box[1]), float(box[2] + x0), float(box[3])], "conf": float(conf)})
    return nms(out, NMS_IOU)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    frames = {}
    for fi in json.loads(args.frames.read_text()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if ok:
            frames[fi] = img
    result = {}
    for cfg in CONFIGS:
        try:
            model = YOLO(cfg["model"])
        except Exception as exc:
            result[cfg["name"]] = {"error": repr(exc)}
            continue
        started = time.time()
        per_frame = {fi: detect(model, img, cfg) for fi, img in frames.items()}
        result[cfg["name"]] = {"seconds": round(time.time() - started, 1), "frames": per_frame}
        print(cfg["name"], round(time.time() - started, 1), "s", flush=True)
    args.output.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
