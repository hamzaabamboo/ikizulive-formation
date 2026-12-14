from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PIPELINE_SRC = Path(__file__).resolve().parent / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from ikizulive_pipeline.appearance import (
    PV9LBJ7HH5K_KEYFRAME_GT,
    extract_or_load_torso_features,
    seed_prototypes_from_keyframes,
)
from ikizulive_pipeline.audio import build_audio_grid
from ikizulive_pipeline.calibration import load_homography, render_floor_scatter_calibration
from ikizulive_pipeline.height_guard import fit_perspective_height_model, guard_detection_foot
from ikizulive_pipeline.jump_filter import process_jumps_and_smooth
from ikizulive_pipeline.pose_lift import build_member_keypoints_tensor, load_pose3d_npz, verify_pose3d_axes
from ikizulive_pipeline.smoothing import ensure_all_10_on_stage
from ikizulive_pipeline.stitcher import stitch_member_trajectories
from ikizulive_pipeline.verify import (
    assert_formation_invariants,
    compute_trajectory_metrics,
    export_annotated_keyframe,
    verify_pv9_spot_checks,
)
from shared.schema.formation import (
    DancerObservation,
    FormationDocument,
    FrameData,
    Member,
    StageConfig,
    VideoMetadata,
)


def _round_kpts(kpts: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    return [(round(k[0], 1), round(k[1], 1), round(k[2], 3)) for k in kpts]


def _round_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (round(bbox[0], 1), round(bbox[1], 1), round(bbox[2], 1), round(bbox[3], 1))


def _round_pose3d(pose: np.ndarray) -> list[tuple[float, float, float]]:
    return [(round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)) for p in pose]


def run_scatter_only(raw: dict, video_path: Path, homography_path: Path, scatter_out: Path) -> dict:
    raw_frames = raw["frames"]
    h_model = fit_perspective_height_model(raw_frames)
    uvs: list[tuple[float, float]] = []
    partial_cnt = 0
    total = 0
    for frame in raw_frames:
        for det in frame["detections"]:
            g = guard_detection_foot(det, h_model)
            if g is None:
                continue
            uvs.append((g[0], g[1]))
            total += 1
            if g[2]:
                partial_cnt += 1
    uv_arr = np.array(uvs, dtype=np.float64)
    stats = render_floor_scatter_calibration(uv_arr, video_path, homography_path, scatter_out)
    stats["height_model"] = {
        "torso_slope": round(h_model.torso_slope, 4),
        "torso_intercept": round(h_model.torso_intercept, 2),
        "inliers": h_model.inliers,
        "partial_detections": partial_cnt,
        "total_detections": total,
    }
    return stats


def run_full_pipeline(
    video_path: Path,
    raw_tracks_path: Path,
    homography_path: Path,
    roster_path: Path,
    prototypes_path: Path,
    features_cache_path: Path,
    output_path: Path,
    scatter_out: Path,
    keyframes_dir: Path,
    audio_wav_path: Path | None = None,
    music_analysis_path: Path | None = None,
    pose3d_path: Path | None = None,
    export_kpts_npz: Path | None = None,
    scatter_only: bool = False,
) -> dict:
    raw = json.loads(raw_tracks_path.read_text())
    if scatter_only:
        return run_scatter_only(raw, video_path, homography_path, scatter_out)

    raw_frames = raw["frames"]
    vmeta = raw["video"]
    fps = float(vmeta["fps"])
    duration_sec = float(vmeta["duration_sec"])

    calibration, matrix = load_homography(homography_path)
    roster_raw = json.loads(roster_path.read_text())
    roster = [Member.model_validate(item) for item in roster_raw]
    roster_colors = {m.id: m.color for m in roster}
    track_member_map = {str(m.number): m.id for m in roster}

    h_model = fit_perspective_height_model(raw_frames)
    features = extract_or_load_torso_features(video_path, raw_frames, features_cache_path)
    keyframe_gt = PV9LBJ7HH5K_KEYFRAME_GT if "PV9lbj7hH5k" in str(vmeta.get("filename", "")) or len(raw_frames) == 7067 else None
    prototypes = seed_prototypes_from_keyframes(raw_frames, features, roster_path, prototypes_path, keyframe_gt=keyframe_gt)
    frame_times = [float(fr.get("t", fr["frame_idx"] / fps)) for fr in raw_frames]

    uvs_list = []
    for f in raw_frames:
        for det in f["detections"]:
            g = guard_detection_foot(det, h_model)
            if g is not None:
                uvs_list.append((g[0], g[1]))
    uvs = np.array(uvs_list, dtype=np.float64)
    scatter_stats = render_floor_scatter_calibration(uvs, video_path, homography_path, scatter_out)

    trajectories, stitch_stats = stitch_member_trajectories(
        raw_frames=raw_frames,
        features=features,
        prototypes=prototypes,
        matrix=matrix,
        height_model=h_model,
        fps=fps,
        keyframe_gt=keyframe_gt,
    )
    trajectories, jump_stats = process_jumps_and_smooth(
        trajectories, fps=fps, frame_times=frame_times, height_model=h_model
    )

    poses_by_tid: dict[int, np.ndarray] = {}
    masks_by_tid: dict[int, np.ndarray] = {}
    kpts_cache_by_tid: dict[int, np.ndarray] = {}
    pose3d_report: dict | None = None
    if pose3d_path is not None and pose3d_path.exists():
        poses_by_tid, masks_by_tid, kpts_cache_by_tid = load_pose3d_npz(pose3d_path)
        tids_sorted = sorted(poses_by_tid.keys())
        pose_stack = np.stack([poses_by_tid[t] for t in tids_sorted], axis=0)
        mask_stack = np.stack([masks_by_tid[t] for t in tids_sorted], axis=0)
        pose3d_report = verify_pose3d_axes(pose_stack, mask_stack)

    raw_active_frames = [int(fr["frame_idx"]) for fr in raw_frames if fr["detections"]]
    raw_active_range = (min(raw_active_frames), max(raw_active_frames)) if raw_active_frames else (0, max(0, len(raw_frames) - 1))

    stage_fill_stats = ensure_all_10_on_stage(
        trajectories=trajectories,
        fps=fps,
        active_start=raw_active_range[0],
        active_end=raw_active_range[1],
        poses_by_tid=poses_by_tid,
        masks_by_tid=masks_by_tid,
        frame_times=frame_times,
        cached_kpts_by_tid=kpts_cache_by_tid,
        matrix=matrix,
    )

    per_frame_dancers: dict[int, list[DancerObservation]] = {}
    for tid in sorted(trajectories.keys()):
        for item in trajectories[tid]:
            fidx = int(item["frame_idx"])
            vis = bool(item.get("visible", True))
            raw_p3 = item.get("pose_3d")
            pose_3d = _round_pose3d(raw_p3) if (vis and raw_p3 is not None) else None
            per_frame_dancers.setdefault(fidx, []).append(
                DancerObservation(
                    track_id=tid,
                    member_id=item["member_id"],
                    x=round(float(item["x"]), 3),
                    y=round(float(item["y"]), 3),
                    z=round(float(item["z"]), 3),
                    is_airborne=bool(item["is_airborne"]),
                    occluded=bool(item.get("occluded", False)),
                    visible=vis,
                    partial=bool(item.get("partial", False)),
                    anchor=item.get("anchor"),
                    raw_x=round(float(item["raw_x"]), 3),
                    raw_y=round(float(item["raw_y"]), 3),
                    heading=round(float(item["heading"]), 4),
                    bbox=_round_bbox(item["bbox"]),
                    foot_uv=(round(float(item["foot_uv"][0]), 1), round(float(item["foot_uv"][1]), 1)),
                    keypoints=_round_kpts(item["keypoints"]),
                    pose_3d=pose_3d,
                    confidence=round(float(item["confidence"]), 4),
                )
            )

    frames: list[FrameData] = []
    for frame in raw_frames:
        fidx = int(frame["frame_idx"])
        frames.append(
            FrameData(
                frame_idx=fidx,
                t=round(float(frame["t"]), 4),
                dancers=per_frame_dancers.get(fidx, []),
            )
        )

    if export_kpts_npz is not None:
        frames_dicts = [
            {
                "frame_idx": f.frame_idx,
                "dancers": [
                    {
                        "track_id": d.track_id,
                        "visible": d.visible,
                        "keypoints": d.keypoints,
                    }
                    for d in f.dancers
                ],
            }
            for f in frames
        ]
        kpts_tensor, present_mask, track_ids = build_member_keypoints_tensor(frames_dicts, num_members=len(roster))
        export_kpts_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            export_kpts_npz,
            keypoints_coco=kpts_tensor,
            present_mask=present_mask,
            track_ids=np.array(track_ids, dtype=np.int32),
        )

    audio_grid = build_audio_grid(audio_wav_path, music_analysis_path, duration_sec=duration_sec)

    doc = FormationDocument(
        video=VideoMetadata(
            title='Ikizulive "Dou-Da? DOING!" (Full)',
            filename=vmeta["filename"],
            fps=fps,
            width=int(vmeta["width"]),
            height=int(vmeta["height"]),
            duration_sec=duration_sec,
            frame_count=int(vmeta["frame_count"]),
            sample_stride=1,
        ),
        stage=StageConfig(
            width_m=10.0,
            depth_m=6.0,
            numbering_step_m=1.0,
            homography=calibration,
        ),
        audio=audio_grid,
        roster=roster,
        track_member_map=track_member_map,
        frames=frames,
        conflicts=[],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    compact_json = json.dumps(doc.model_dump(mode="json"), separators=(",", ":"))
    output_path.write_text(compact_json)
    validated = FormationDocument.model_validate_json(output_path.read_text())

    kf_targets = [(1, 1428), (2, 4239), (3, 6286)]
    for idx, fidx in kf_targets:
        if fidx < len(validated.frames):
            export_annotated_keyframe(
                video_path=video_path,
                frame_data=validated.frames[fidx],
                out_path=keyframes_dir / f"keyframe_full_{idx}.jpg",
                roster_colors=roster_colors,
            )
    if 307 < len(validated.frames):
        export_annotated_keyframe(
            video_path=video_path,
            frame_data=validated.frames[307],
            out_path=keyframes_dir / "keyframe_f307.jpg",
            roster_colors=roster_colors,
        )

    metrics = compute_trajectory_metrics(validated, active_range=raw_active_range, height_model=h_model)
    assert_formation_invariants(validated, metrics)
    spot_checks = verify_pv9_spot_checks(validated) if keyframe_gt is not None else None
    return {
        "output_bytes": output_path.stat().st_size,
        "height_model": {
            "torso_slope": round(h_model.torso_slope, 4),
            "torso_intercept": round(h_model.torso_intercept, 2),
            "inliers": h_model.inliers,
        },
        "scatter": scatter_stats,
        "stitch": stitch_stats,
        "jumps": jump_stats,
        "stage_fill": stage_fill_stats,
        "pose3d": pose3d_report,
        "audio": {
            "bpm": validated.audio.bpm,
            "beats": len(validated.audio.beats),
            "downbeats": len(validated.audio.downbeats),
            "beat_positions": len(validated.audio.beat_positions),
            "segments": [(s.label, s.start, s.end) for s in validated.audio.segments],
            "rms_30hz": len(validated.audio.rms_30hz),
            "bars_8count": len(validated.audio.bars_8count),
        },
        "metrics": metrics,
        "spot_checks": spot_checks,
        "keyframes": [1428, 4239, 6286, 307],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-song Ikizulive formation pipeline")
    parser.add_argument("--video", type=Path, default=REPO_ROOT / "data/output/full.mp4")
    parser.add_argument("--raw-tracks", type=Path, default=REPO_ROOT / "data/output/raw_tracks_full.json")
    parser.add_argument("--homography", type=Path, default=REPO_ROOT / "pipeline/homography_default.json")
    parser.add_argument("--roster", type=Path, default=REPO_ROOT / "shared/roster/ikizulive.json")
    parser.add_argument("--prototypes", type=Path, default=REPO_ROOT / "pipeline/member_prototypes.json")
    parser.add_argument("--features-cache", type=Path, default=REPO_ROOT / "data/output/torso_poly_features.npz")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/output/full.formation.json")
    parser.add_argument("--scatter-out", type=Path, default=REPO_ROOT / "data/output/floor_scatter_calibration.jpg")
    parser.add_argument("--keyframes-dir", type=Path, default=REPO_ROOT / "data/output")
    parser.add_argument("--audio-wav", type=Path, default=REPO_ROOT / "data/audio/full.wav")
    parser.add_argument("--music-analysis", type=Path, default=REPO_ROOT / "data/output/music_analysis.json")
    parser.add_argument("--pose3d", type=Path, default=REPO_ROOT / "data/output/pose3d_clean.npz")
    parser.add_argument("--export-kpts-npz", type=Path, default=None)
    parser.add_argument("--scatter-only", action="store_true")
    args = parser.parse_args()

    report = run_full_pipeline(
        video_path=args.video,
        raw_tracks_path=args.raw_tracks,
        homography_path=args.homography,
        roster_path=args.roster,
        prototypes_path=args.prototypes,
        features_cache_path=args.features_cache,
        output_path=args.output,
        scatter_out=args.scatter_out,
        keyframes_dir=args.keyframes_dir,
        audio_wav_path=args.audio_wav,
        music_analysis_path=args.music_analysis,
        pose3d_path=args.pose3d,
        export_kpts_npz=args.export_kpts_npz,
        scatter_only=args.scatter_only,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
