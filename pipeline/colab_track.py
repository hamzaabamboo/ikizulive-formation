from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def compute_foot_uv(kpts: list[list[float]], bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    l_ank, r_ank = kpts[15], kpts[16]
    if l_ank[2] > 0.3 and r_ank[2] > 0.3:
        return ((l_ank[0] + r_ank[0]) * 0.5, (l_ank[1] + r_ank[1]) * 0.5)
    if l_ank[2] > 0.3:
        return (l_ank[0], l_ank[1])
    if r_ank[2] > 0.3:
        return (r_ank[0], r_ank[1])
    x1, _, x2, y2 = bbox
    return ((x1 + x2) * 0.5, y2)


def compute_heading(kpts: list[list[float]]) -> float:
    l_sh, r_sh = kpts[5], kpts[6]
    if l_sh[2] > 0.3 and r_sh[2] > 0.3:
        dx = r_sh[0] - l_sh[0]
        dy = r_sh[1] - l_sh[1]
        return round(math.atan2(-dy, -dx), 4)
    return 0.0


def _to_cie_lab(bgr_crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def _median_lab_in_rect(
    img_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> list[float] | None:
    h, w = img_bgr.shape[:2]
    ix1 = max(0, min(w - 1, int(round(min(x1, x2)))))
    ix2 = max(0, min(w, int(round(max(x1, x2)))))
    iy1 = max(0, min(h - 1, int(round(min(y1, y2)))))
    iy2 = max(0, min(h, int(round(max(y1, y2)))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    crop = img_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return None
    lab = _to_cie_lab(crop).reshape(-1, 3)
    med = np.median(lab, axis=0)
    return [round(float(med[0]), 1), round(float(med[1]), 1), round(float(med[2]), 1)]


def extract_appearance(
    img_bgr: np.ndarray,
    kpts: list[list[float]],
    bbox: tuple[float, float, float, float],
) -> tuple[list[float], float, list[float]]:
    bx1, by1, bx2, by2 = bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    sh_pts = [kpts[i] for i in (5, 6) if kpts[i][2] >= 0.25]
    hp_pts = [kpts[i] for i in (11, 12) if kpts[i][2] >= 0.25]

    if sh_pts and hp_pts:
        sh_y = sum(p[1] for p in sh_pts) / len(sh_pts)
        hp_y = sum(p[1] for p in hp_pts) / len(hp_pts)
        xs = [p[0] for p in sh_pts + hp_pts]
        cx = sum(xs) / len(xs)
        span_x = max(max(xs) - min(xs), 0.35 * bw)
        top = sh_y + 0.15 * (hp_y - sh_y)
        bot = sh_y + 0.80 * (hp_y - sh_y)
        half_w = max(4.0, 0.32 * span_x)
        bib_lab = _median_lab_in_rect(img_bgr, cx - half_w, top, cx + half_w, bot)
    else:
        bib_lab = _median_lab_in_rect(
            img_bgr,
            bx1 + 0.28 * bw,
            by1 + 0.20 * bh,
            bx2 - 0.28 * bw,
            by1 + 0.48 * bh,
        )

    if bib_lab is None:
        bib_lab = [50.0, 0.0, 0.0]

    h, w = img_bgr.shape[:2]
    leg_pixels: list[np.ndarray] = []
    half_strip = max(3.0, 0.08 * bw)
    for hip_i, knee_i, ank_i in ((11, 13, 15), (12, 14, 16)):
        hip, knee, ank = kpts[hip_i], kpts[knee_i], kpts[ank_i]
        pts = [p for p in (hip, knee, ank) if p[2] >= 0.25]
        if len(pts) < 2:
            continue
        for p_a, p_b in zip(pts[:-1], pts[1:]):
            mx = 0.5 * (p_a[0] + p_b[0])
            y_lo = min(p_a[1], p_b[1])
            y_hi = max(p_a[1], p_b[1])
            ix1 = max(0, min(w - 1, int(round(mx - half_strip))))
            ix2 = max(0, min(w, int(round(mx + half_strip))))
            iy1 = max(0, min(h - 1, int(round(y_lo + 0.15 * (y_hi - y_lo)))))
            iy2 = max(0, min(h, int(round(y_hi - 0.15 * (y_hi - y_lo)))))
            if ix2 > ix1 and iy2 > iy1:
                leg_pixels.append(_to_cie_lab(img_bgr[iy1:iy2, ix1:ix2]).reshape(-1, 3))

    if leg_pixels:
        stacked = np.concatenate(leg_pixels, axis=0)
        med = np.median(stacked, axis=0)
        pants_lab = [round(float(med[0]), 1), round(float(med[1]), 1), round(float(med[2]), 1)]
    else:
        fallback = _median_lab_in_rect(
            img_bgr,
            bx1 + 0.28 * bw,
            by1 + 0.55 * bh,
            bx2 - 0.28 * bw,
            by1 + 0.85 * bh,
        )
        pants_lab = fallback if fallback is not None else [50.0, 0.0, 0.0]

    return bib_lab, pants_lab[0], pants_lab


TRACKER_CONFIG = """tracker_type: botsort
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


EXTRA_CONF = 0.10
EXTRA_IOU = 0.7


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _detection(img_bgr: np.ndarray, box: list[float], conf: float, kpts: list[list[float]]) -> dict:
    bbox = (round(box[0], 1), round(box[1], 1), round(box[2], 1), round(box[3], 1))
    foot_u, foot_v = compute_foot_uv(kpts, bbox)
    bib_lab, pants_luma, pants_lab = extract_appearance(img_bgr, kpts, bbox)
    return {
        "bbox": list(bbox),
        "foot_uv": [round(foot_u, 1), round(foot_v, 1)],
        "keypoints": [[round(k[0], 1), round(k[1], 1), round(k[2], 3)] for k in kpts],
        "confidence": round(float(conf), 4),
        "heading": compute_heading(kpts),
        "bib_lab": bib_lab,
        "pants_luma": pants_luma,
        "pants_lab": pants_lab,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO-pose + BoT-SORT tracking with appearance features")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="yolo11x-pose.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30000.0 / 1001.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    device_arg: int | str = int(args.device) if args.device.isdigit() else args.device
    model = YOLO(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tracker_path = args.output.with_name("botsort_recall.yaml")
    tracker_path.write_text(TRACKER_CONFIG)
    pre_track: list[tuple[list, list, list]] = []

    def capture(predictor) -> None:
        r = predictor.results[0]
        if r.boxes is None or r.keypoints is None:
            pre_track.append(([], [], []))
            return
        pre_track.append((r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.keypoints.data.cpu().tolist()))

    model.add_callback("on_predict_postprocess_end", capture)
    results = model.track(
        source=str(args.video),
        tracker=str(tracker_path),
        persist=True,
        imgsz=args.imgsz,
        conf=min(args.conf, EXTRA_CONF),
        iou=0.6,
        device=device_arg,
        half=args.half,
        stream=True,
        verbose=False,
    )

    frames: list[dict] = []
    for frame_idx, res in enumerate(results):
        t = round(frame_idx / fps, 4)
        img_bgr = res.orig_img
        detections: list[dict] = []
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids = res.boxes.id.int().cpu().tolist()
            boxes = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            kpts_all = res.keypoints.data.cpu().tolist()
            for track_id, box, conf, kpts in zip(ids, boxes, confs, kpts_all):
                if conf < args.conf:
                    continue
                detections.append({"track_id": int(track_id), **_detection(img_bgr, box, conf, kpts)})
        raw_boxes, raw_confs, raw_kpts = pre_track[frame_idx] if frame_idx < len(pre_track) else ([], [], [])
        extra = [
            _detection(img_bgr, box, conf, kpts)
            for box, conf, kpts in zip(raw_boxes, raw_confs, raw_kpts)
            if all(_iou(box, d["bbox"]) < EXTRA_IOU for d in detections)
        ]
        frames.append({"frame_idx": frame_idx, "t": t, "detections": detections, "extra_detections": extra})
        if (frame_idx + 1) % 250 == 0:
            print(f"Processed {frame_idx + 1}/{frame_count_meta} frames ({len(detections)} detections)", flush=True)

    payload = {
        "video": {
            "filename": args.video.name,
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": len(frames) or frame_count_meta,
            "duration_sec": round((len(frames) or frame_count_meta) / fps, 4),
        },
        "frames": frames,
    }
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {len(frames)} frames to {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
