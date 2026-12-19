from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

from track_features import build_detection


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CoMotion multi-person tracking into raw_tracks.json")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=1_000_000_000)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    import demo
    from comotion_demo.utils import dataloading, helper
    from comotion_demo.utils import track as track_utils
    from comotion_demo.utils.smpl_kinematics import SMPLKinematics

    cache = args.output.with_suffix(".pt")
    demo.track_poses(args.video, cache, 0, args.max_frames)
    _, K = next(dataloading.yield_image_and_K(args.video, 0, 1, 1))
    K = K.cpu()
    preds = torch.load(cache, weights_only=False, map_location="cpu")

    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30000.0 / 1001.0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), args.max_frames)

    decoder = SMPLKinematics().eval()
    with torch.no_grad():
        params = {k: preds[k] for k in ("betas", "pose", "trans")}
        joints = helper.project_to_2d(K, decoder(**params, output_format="joints_coco"))
        boxes = track_utils.bboxes_from_smpl(decoder, params, (height, width), K)
    by_frame: dict[int, list[int]] = {}
    for row, frame_idx in enumerate(preds["frame_idx"].tolist()):
        by_frame.setdefault(int(frame_idx), []).append(row)

    frames: list[dict] = []
    for frame_idx in range(total):
        ok, img_bgr = cap.read()
        if not ok:
            break
        detections = []
        for row in by_frame.get(frame_idx, []):
            (x1, y1), (x2, y2) = boxes[row].tolist()
            kpts = [[float(x), float(y), 1.0] for x, y in joints[row].tolist()]
            detections.append({"track_id": int(preds["id"][row]), **build_detection(img_bgr, [x1, y1, x2, y2], 1.0, kpts)})
        frames.append({"frame_idx": frame_idx, "t": round(frame_idx / fps, 4), "detections": detections, "extra_detections": []})
        if (frame_idx + 1) % 250 == 0:
            print(f"Converted {frame_idx + 1}/{total} frames", flush=True)
    cap.release()

    payload = {
        "video": {
            "filename": args.video.name, "fps": fps, "width": width, "height": height,
            "frame_count": len(frames), "duration_sec": round(len(frames) / fps, 4), "tracker": "comotion",
        },
        "frames": frames,
    }
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
