from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schema.formation import (
    AudioGrid,
    DancerObservation,
    FormationDocument,
    FrameData,
    HomographyCalibration,
    Member,
    StageConfig,
    VideoMetadata,
)


def load_or_run_tracks(raw_tracks_path: Path, video_path: Path, force_track: bool) -> dict:
    if raw_tracks_path.exists() and not force_track:
        return json.loads(raw_tracks_path.read_text())

    from pipeline.track_features import compute_foot_uv, compute_heading
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30000.0 / 1001.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    model = YOLO("yolo11m-pose.pt")
    results = model.track(
        source=str(video_path),
        tracker="botsort.yaml",
        persist=True,
        imgsz=960,
        conf=0.25,
        iou=0.6,
        stream=True,
        verbose=False,
    )

    frames: list[dict] = []
    for frame_idx, res in enumerate(results):
        t = round(frame_idx / fps, 4)
        detections: list[dict] = []
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids = res.boxes.id.int().cpu().tolist()
            boxes = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            kpts_all = res.keypoints.data.cpu().tolist()
            for track_id, box, conf, kpts in zip(ids, boxes, confs, kpts_all):
                bbox = (round(box[0], 2), round(box[1], 2), round(box[2], 2), round(box[3], 2))
                foot_u, foot_v = compute_foot_uv(kpts, bbox)
                detections.append(
                    {
                        "track_id": int(track_id),
                        "bbox": list(bbox),
                        "foot_uv": [round(foot_u, 2), round(foot_v, 2)],
                        "keypoints": [[round(k[0], 2), round(k[1], 2), round(k[2], 3)] for k in kpts],
                        "confidence": round(float(conf), 4),
                        "heading": compute_heading(kpts),
                    }
                )
        frames.append({"frame_idx": frame_idx, "t": t, "detections": detections})

    payload = {
        "video": {
            "filename": video_path.name,
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": len(frames) or frame_count_meta,
            "duration_sec": round((len(frames) or frame_count_meta) / fps, 4),
        },
        "frames": frames,
    }
    raw_tracks_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tracks_path.write_text(json.dumps(payload))
    return payload


def build_homography(homography_path: Path) -> tuple[HomographyCalibration, np.ndarray]:
    data = json.loads(homography_path.read_text())
    src = np.array(data["image_points"], dtype=np.float32)
    dst = np.array(data["stage_points"], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    calibration = HomographyCalibration(
        matrix=tuple(tuple(float(v) for v in row) for row in matrix.tolist()),
        image_points=tuple((float(p[0]), float(p[1])) for p in data["image_points"]),
        stage_points=tuple((float(p[0]), float(p[1])) for p in data["stage_points"]),
        calibrated=bool(data.get("calibrated", True)),
    )
    return calibration, matrix


def smooth_track_positions(raw_frames: list[dict], matrix: np.ndarray) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    per_track: dict[int, list[tuple[int, float, float]]] = {}
    for frame in raw_frames:
        fidx = int(frame["frame_idx"])
        dets = frame["detections"]
        if not dets:
            continue
        pts = np.array([[d["foot_uv"]] for d in dets], dtype=np.float32)
        projected = cv2.perspectiveTransform(pts, matrix)
        for d, proj in zip(dets, projected):
            tid = int(d["track_id"])
            rx, ry = float(proj[0][0]), float(proj[0][1])
            per_track.setdefault(tid, []).append((fidx, rx, ry))

    resolved: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for tid, obs in per_track.items():
        obs.sort(key=lambda item: item[0])
        segments: list[list[tuple[int, float, float]]] = []
        for item in obs:
            if not segments or item[0] - segments[-1][-1][0] > 1:
                segments.append([item])
            else:
                segments[-1].append(item)

        for seg in segments:
            n = len(seg)
            xs = np.array([p[1] for p in seg], dtype=np.float64)
            ys = np.array([p[2] for p in seg], dtype=np.float64)
            win = min(15, n if n % 2 == 1 else n - 1)
            if win >= 5:
                s_xs = savgol_filter(xs, window_length=win, polyorder=2)
                s_ys = savgol_filter(ys, window_length=win, polyorder=2)
            else:
                s_xs, s_ys = xs, ys
            for idx, (fidx, rx, ry) in enumerate(seg):
                resolved[(fidx, tid)] = (
                    round(float(s_xs[idx]), 4),
                    round(float(s_ys[idx]), 4),
                    round(rx, 4),
                    round(ry, 4),
                )
    return resolved


def pick_keyframe_indices(raw_frames: list[dict]) -> tuple[int, int]:
    def best_in_range(start_idx: int, end_idx: int) -> int:
        best_idx = start_idx
        best_score = (-1, -1.0)
        for frame in raw_frames:
            fidx = int(frame["frame_idx"])
            if not (start_idx <= fidx <= end_idx):
                continue
            dets = frame["detections"]
            if not dets:
                continue
            xs = sorted(d["foot_uv"][0] for d in dets)
            min_gap = min((xs[i + 1] - xs[i] for i in range(len(xs) - 1)), default=0.0)
            score = (-abs(len(dets) - 10), len(dets), min_gap)
            if score > best_score:
                best_score = score
                best_idx = fidx
        return best_idx

    n = len(raw_frames)
    f1 = best_in_range(int(n * 0.15), int(n * 0.40))
    f2 = best_in_range(int(n * 0.70), int(n * 0.95))
    return f1, f2


def export_annotated_keyframe(
    video_path: Path,
    frame_data: FrameData,
    out_path: Path,
    roster_colors: dict[str, str],
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_data.frame_idx)
    ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        raise RuntimeError(f"Could not read frame {frame_data.frame_idx} from {video_path}")

    palette = [
        (0, 215, 255),
        (255, 180, 0),
        (120, 255, 120),
        (80, 100, 255),
        (255, 130, 255),
        (255, 220, 100),
        (180, 255, 255),
        (255, 90, 170),
        (50, 220, 50),
        (230, 230, 230),
    ]

    for dancer in frame_data.dancers:
        x1, y1, x2, y2 = (int(round(v)) for v in dancer.bbox)
        color = palette[dancer.track_id % len(palette)]
        if dancer.member_id and dancer.member_id in roster_colors:
            hex_c = roster_colors[dancer.member_id].lstrip("#")
            if len(hex_c) == 6:
                r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
                color = (b, g, r)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        fu, fv = int(round(dancer.foot_uv[0])), int(round(dancer.foot_uv[1]))
        cv2.circle(img, (fu, fv), 5, (0, 0, 255), -1)

        label = f"#{dancer.track_id}"
        if dancer.member_id:
            label = f"#{dancer.track_id} {dancer.member_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ly = max(th + 8, y1 - 6)
        cv2.rectangle(img, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), (15, 15, 20), -1)
        cv2.putText(img, label, (x1 + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    header = f"frame={frame_data.frame_idx} t={frame_data.t:.2f}s dancers={len(frame_data.dancers)}"
    cv2.rectangle(img, (12, 12), (460, 46), (15, 15, 20), -1)
    cv2.putText(img, header, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def run_pipeline(
    video_path: Path,
    raw_tracks_path: Path,
    homography_path: Path,
    roster_path: Path,
    track_map_path: Path,
    output_path: Path,
    keyframe1_out: Path,
    keyframe2_out: Path,
    keyframe1_idx: int | None,
    keyframe2_idx: int | None,
    force_track: bool,
) -> FormationDocument:
    raw = load_or_run_tracks(raw_tracks_path, video_path, force_track=force_track)
    calibration, matrix = build_homography(homography_path)
    roster_items = json.loads(roster_path.read_text())
    roster = [Member.model_validate(item) for item in roster_items]
    roster_colors = {m.id: m.color for m in roster}

    track_member_map: dict[str, str] = {}
    if track_map_path.exists():
        track_member_map = {str(k): str(v) for k, v in json.loads(track_map_path.read_text()).items()}

    raw_frames = raw["frames"]
    smoothed = smooth_track_positions(raw_frames, matrix)

    frames: list[FrameData] = []
    for frame in raw_frames:
        fidx = int(frame["frame_idx"])
        dancers: list[DancerObservation] = []
        for det in frame["detections"]:
            tid = int(det["track_id"])
            sx, sy, rx, ry = smoothed[(fidx, tid)]
            dancers.append(
                DancerObservation(
                    track_id=tid,
                    member_id=track_member_map.get(str(tid)),
                    x=sx,
                    y=sy,
                    raw_x=rx,
                    raw_y=ry,
                    heading=float(det.get("heading", 0.0)),
                    bbox=tuple(float(v) for v in det["bbox"]),
                    foot_uv=tuple(float(v) for v in det["foot_uv"]),
                    keypoints=[tuple(float(v) for v in kp) for kp in det["keypoints"]],
                    confidence=float(det["confidence"]),
                )
            )
        frames.append(FrameData(frame_idx=fidx, t=float(frame["t"]), dancers=dancers))

    vmeta = raw["video"]
    doc = FormationDocument(
        video=VideoMetadata(
            title='Ikizulive "Dou-Da? DOING!" (PoC 30s)',
            filename=vmeta["filename"],
            fps=float(vmeta["fps"]),
            width=int(vmeta["width"]),
            height=int(vmeta["height"]),
            duration_sec=float(vmeta["duration_sec"]),
            frame_count=int(vmeta["frame_count"]),
            sample_stride=1,
        ),
        stage=StageConfig(
            width_m=10.0,
            depth_m=6.0,
            numbering_step_m=1.0,
            homography=calibration,
        ),
        audio=AudioGrid(bpm=120.0),
        roster=roster,
        track_member_map=track_member_map,
        frames=frames,
        conflicts=[],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc.model_dump_json())
    validated = FormationDocument.model_validate_json(output_path.read_text())

    auto_k1, auto_k2 = pick_keyframe_indices(raw_frames)
    k1 = keyframe1_idx if keyframe1_idx is not None else auto_k1
    k2 = keyframe2_idx if keyframe2_idx is not None else auto_k2

    if frames:
        export_annotated_keyframe(video_path, validated.frames[k1], keyframe1_out, roster_colors)
        export_annotated_keyframe(video_path, validated.frames[k2], keyframe2_out, roster_colors)

    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ikizulive PoC formation pipeline")
    parser.add_argument("--video", type=Path, default=REPO_ROOT / "data/output/sample.mp4")
    parser.add_argument("--raw-tracks", type=Path, default=REPO_ROOT / "data/output/raw_tracks.json")
    parser.add_argument("--homography", type=Path, default=REPO_ROOT / "pipeline/homography_default.json")
    parser.add_argument("--roster", type=Path, default=REPO_ROOT / "shared/roster/ikizulive.json")
    parser.add_argument("--track-map", type=Path, default=REPO_ROOT / "pipeline/track_member_map.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/output/sample.formation.json")
    parser.add_argument("--keyframe1-out", type=Path, default=REPO_ROOT / "data/output/keyframe_tracks.jpg")
    parser.add_argument("--keyframe2-out", type=Path, default=REPO_ROOT / "data/output/keyframe_tracks_2.jpg")
    parser.add_argument("--keyframe1-idx", type=int, default=None)
    parser.add_argument("--keyframe2-idx", type=int, default=None)
    parser.add_argument("--run-tracking", action="store_true")
    args = parser.parse_args()

    doc = run_pipeline(
        video_path=args.video,
        raw_tracks_path=args.raw_tracks,
        homography_path=args.homography,
        roster_path=args.roster,
        track_map_path=args.track_map,
        output_path=args.output,
        keyframe1_out=args.keyframe1_out,
        keyframe2_out=args.keyframe2_out,
        keyframe1_idx=args.keyframe1_idx,
        keyframe2_idx=args.keyframe2_idx,
        force_track=args.run_tracking,
    )

    all_dancers = [d for f in doc.frames for d in f.dancers]
    xs = [d.x for d in all_dancers]
    ys = [d.y for d in all_dancers]
    track_ids = sorted({d.track_id for d in all_dancers})
    print(
        f"Saved {args.output} | frames={len(doc.frames)} fps={doc.video.fps:.2f} "
        f"tracks={len(track_ids)} avg_dancers={len(all_dancers)/len(doc.frames):.2f} "
        f"x=[{min(xs):.2f}, {max(xs):.2f}] y=[{min(ys):.2f}, {max(ys):.2f}]"
    )


if __name__ == "__main__":
    main()
