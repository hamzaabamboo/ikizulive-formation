from __future__ import annotations

import numpy as np

from ikizulive_pipeline.pose_gap_fill import fill_long_gaps_with_unison
from ikizulive_pipeline.pose_kinematics import (
    JOINTS,
    gaussian_smooth,
    keypoints_swapped,
    smooth_heading,
    stabilize_pose_sequence,
    swap_keypoint_sides,
    torso_heading,
)

TRACK_SLOTS = 10
POSITION_SIGMA = 1.5
KP_LOOKBACK = 6


def _index(doc: dict) -> dict[int, list[tuple[int, dict]]]:
    per_track: dict[int, list[tuple[int, dict]]] = {}
    for i, frame in enumerate(doc["frames"]):
        for dancer in frame["dancers"]:
            if dancer.get("visible", True):
                per_track.setdefault(dancer["track_id"], []).append((i, dancer))
    return per_track


def _contiguous_runs(entries: list[tuple[int, dict]]) -> list[list[tuple[int, dict]]]:
    runs: list[list[tuple[int, dict]]] = []
    for entry in entries:
        if runs and entry[0] == runs[-1][-1][0] + 1:
            runs[-1].append(entry)
        else:
            runs.append([entry])
    return runs


def _smooth_positions(run: list[tuple[int, dict]]) -> None:
    xy = np.array([[d["x"], d["y"]] for _, d in run])
    smoothed = gaussian_smooth(xy, POSITION_SIGMA)
    for (_, dancer), (x, y) in zip(run, smoothed):
        dancer["x"] = round(float(x), 4)
        dancer["y"] = round(float(y), 4)


def _fix_keypoint_sides(entries: list[tuple[int, dict]]) -> int:
    swaps = 0
    last: np.ndarray | None = None
    last_index = -10**9
    for i, dancer in entries:
        if dancer.get("occluded"):
            continue
        kp = np.array(dancer["keypoints"], dtype=float)
        if last is not None and i - last_index <= KP_LOOKBACK and keypoints_swapped(kp, last):
            kp = swap_keypoint_sides(kp)
            swaps += 1
        dancer["keypoints"] = [[round(float(v), 2) for v in row[:2]] + [round(float(row[2]), 3)] for row in kp]
        last = kp
        last_index = i
    return swaps


def _observed_poses(n_frames: int, entries: list[tuple[int, dict]]) -> np.ndarray:
    poses = np.full((n_frames, JOINTS, 3), np.nan)
    for i, dancer in entries:
        pose = dancer.get("pose_3d")
        if pose and len(pose) == JOINTS and not dancer.get("occluded"):
            poses[i] = pose
    return poses


def _stabilize_pose(entries: list[tuple[int, dict]], full_poses: np.ndarray) -> dict:
    poses = full_poses[[i for i, _ in entries]]
    joints, info = stabilize_pose_sequence(poses)
    heading = smooth_heading(torso_heading(joints))
    for k, (_, dancer) in enumerate(entries):
        dancer["pose_3d"] = [[round(float(v), 4) for v in row] for row in joints[k]]
        dancer["heading"] = round(float(heading[k]), 4)
        dancer["pose_stable"] = True
    return info


def stabilize_document(doc: dict) -> dict:
    report: dict[str, object] = {"members": {}}
    per_track = _index(doc)
    n_frames = len(doc["frames"])
    pose_tracks = {tid: _observed_poses(n_frames, entries) for tid, entries in per_track.items()}
    report["unison_filled_frames"] = fill_long_gaps_with_unison(pose_tracks)
    for track_id, entries in sorted(per_track.items()):
        for run in _contiguous_runs(entries):
            _smooth_positions(run)
        kp_swaps = _fix_keypoint_sides(entries)
        info = _stabilize_pose(entries, pose_tracks[track_id])
        report["members"][str(track_id)] = {
            "frames": len(entries),
            "keypoint_lr_swaps_fixed": kp_swaps,
            "pose_lr_swaps_fixed": info["lr_swaps_fixed"],
            "bone_lengths": info["bone_lengths"],
        }
    return report
