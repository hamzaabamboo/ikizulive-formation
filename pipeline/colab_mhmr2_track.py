from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from multihmr2 import init_hmr_session
from multihmr2.tracker import FeatPelvisTracker
from multihmr2.utils import perspective_projection

from track_features import build_detection

ANNY_TO_COCO = (
    None, "eye.L", "eye.R", None, None,
    "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
    "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R",
)
COCO_NOSE, COCO_EARS = 0, (3, 4)


def input_mapping(width: int, height: int, img_size: int, patch_size: int) -> tuple[float, float, float]:
    scale = max(width, height) / img_size
    rw, rh = round(width / scale), round(height / scale)
    pad_left = (math.ceil(rw / patch_size) * patch_size - rw) // 2
    pad_top = (math.ceil(rh / patch_size) * patch_size - rh) // 2
    return width / rw, pad_left, pad_top


def coco_keypoints(j2d: torch.Tensor, nose: torch.Tensor, conf: float, index: list[int | None]) -> list[list[float]]:
    kpts = []
    for coco_i, anny_i in enumerate(index):
        if coco_i == COCO_NOSE:
            x, y = nose.tolist()
        elif anny_i is None:
            kpts.append([0.0, 0.0, 0.0])
            continue
        else:
            x, y = j2d[anny_i].tolist()
        kpts.append([x, y, 0.0 if coco_i in COCO_EARS else conf])
    return kpts


def track_people(session, tracker: FeatPelvisTracker, frame_idx: int, rgb) -> tuple[torch.Tensor, object]:
    pred = session(rgb)
    if len(pred) == 0:
        return torch.empty((0,), dtype=torch.long), pred
    persons = pred.persons
    pelvis_xyz = persons.transl_pelvis.clone().float()
    pelvis_ijn = torch.cat([persons.j2d[:, 0] / session.img_size, torch.log(1 / pelvis_xyz[:, 2:3].clamp_min(1e-5))], dim=-1).float()
    pelvis_ori = persons.bone_poses[:, 0, :3, :3].clone().float()
    ids = tracker.track_next_frame(frame_idx, persons.trackfeat.clone().float(), pelvis_xyz, pelvis_ijn, pelvis_ori)
    return ids, pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-HMR 2 detection, mesh recovery and tracking into raw_tracks.json")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bone-labels", type=Path, required=True)
    parser.add_argument("--body-vertices", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    labels = json.loads(args.bone_labels.read_text())
    body = json.loads(args.body_vertices.read_text())
    nose_vertex = int(body["nose_vertex"])
    body_ids = torch.tensor(body["body_vertices"], dtype=torch.long)
    index = [labels.index(name) if name else None for name in ANNY_TO_COCO]
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30000.0 / 1001.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    session = init_hmr_session(str(args.checkpoint))
    scale, pad_left, pad_top = input_mapping(width, height, session.img_size, session.patch_size)
    tracker = FeatPelvisTracker()
    tracker.reset()

    frames: list[dict] = []
    frame_idx = 0
    while True:
        ok, img_bgr = cap.read()
        if not ok or (args.max_frames and frame_idx >= args.max_frames):
            break
        ids, pred = track_people(session, tracker, frame_idx, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        detections: list[dict] = []
        if len(ids):
            persons = pred.persons
            if persons.v3d.shape[1] <= max(nose_vertex, int(body_ids.max())):
                raise RuntimeError(f"Expected the full Anny mesh, got {persons.v3d.shape[1]} vertices")
            K = pred.K.float().reshape(-1, 3, 3)[:1].expand(len(ids), 3, 3)
            verts2d = perspective_projection(persons.v3d.float(), K)
            offset = torch.tensor([pad_left, pad_top])
            verts2d = (verts2d - offset) * scale
            j2d = (persons.j2d.float() - offset) * scale
            for p, tid in enumerate(ids.tolist()):
                conf = float(persons.conf[p].flatten()[0])
                skin = verts2d[p, body_ids]
                lo, hi = skin.min(dim=0).values, skin.max(dim=0).values
                box = [max(0.0, float(lo[0])), max(0.0, float(lo[1])), min(float(width), float(hi[0])), min(float(height), float(hi[1]))]
                kpts = coco_keypoints(j2d[p], verts2d[p, nose_vertex], conf, index)
                detections.append({"track_id": int(tid), **build_detection(img_bgr, box, conf, kpts)})
        frames.append({"frame_idx": frame_idx, "t": round(frame_idx / fps, 4), "detections": detections, "extra_detections": []})
        frame_idx += 1
        if frame_idx % 250 == 0:
            print(f"Processed {frame_idx}/{frame_count_meta} frames ({len(detections)} detections)", flush=True)
    cap.release()

    payload = {
        "video": {
            "filename": args.video.name,
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": len(frames) or frame_count_meta,
            "duration_sec": round((len(frames) or frame_count_meta) / fps, 4),
            "tracker": "multi-hmr2",
        },
        "frames": frames,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {len(frames)} frames to {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
