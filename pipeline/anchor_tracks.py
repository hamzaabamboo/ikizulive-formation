import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from src.ikizulive_pipeline.calibration import project_uv
from src.ikizulive_pipeline.ground_contact import support_offset
from src.ikizulive_pipeline.label_remap import load_keyframe_labels, resolve_labels
from src.ikizulive_pipeline.pose_kinematics import smooth_heading, stabilize_pose_sequence, torso_heading


def anchored_detections(raw: list[dict], labels: dict, matches: dict) -> dict:
    identities = {(i, d["track_id"]): name for (i, name), d in matches.items() if d}
    by_track = defaultdict(dict)
    for i, frame in enumerate(raw):
        for detection in frame["detections"]:
            by_track[detection["track_id"]][i] = detection

    candidates = defaultdict(dict)
    seeds = defaultdict(list)
    for frame, assignments in sorted(labels.items()):
        for track, member in assignments.items():
            seeds[track].append((frame, member))
    for frame, assignments in labels.items():
        for track, member in assignments.items():
            detections = by_track[track]
            index = seeds[track].index((frame, member))
            for direction in (-1, 1):
                reach = len(raw)
                neighbor = index + direction
                if 0 <= neighbor < len(seeds[track]):
                    other, name = seeds[track][neighbor]
                    reach = (abs(other - frame) + 1) // 2
                    if name == member:
                        reach += 1
                for offset in range(reach):
                    i = frame + direction * offset
                    if i not in detections:
                        break
                    if offset and identities.get((i, track), member) != member:
                        break
                    if offset < candidates[i].get(member, (np.inf,))[0]:
                        candidates[i][member] = offset, detections[i]
    return candidates


def repair_path(track: list[dict], changed: np.ndarray, fps: float) -> None:
    positions = np.array([[d["x"], d["y"]] for d in track])
    active = np.array([d["visible"] for d in track])
    observed = np.array([d["visible"] and not d["occluded"] for d in track])
    if not observed.any():
        return
    near = gaussian_filter1d(changed.astype(float), fps / 3) > 0
    gaps = near & ~observed & active
    for axis in range(2):
        positions[gaps, axis] = np.interp(np.flatnonzero(gaps), np.flatnonzero(observed), positions[observed, axis])
    smoothed = gaussian_filter1d(positions, 2, axis=0)
    positions[near & active] = smoothed[near & active]
    limit = 4.35 / fps
    for direction in (1, -1):
        points = positions[::direction]
        valid = active[::direction]
        for i in range(1, len(points)):
            if not (valid[i] and valid[i - 1] and near[::direction][i]):
                continue
            step = points[i] - points[i - 1]
            distance = np.linalg.norm(step)
            if distance > limit:
                points[i] = points[i - 1] + step * (limit / distance)
    for dancer, point in zip(track, positions.round(4).tolist()):
        dancer["x"], dancer["y"] = point
    indices = np.flatnonzero(active)
    poses = np.array([track[i]["pose_3d"] for i in indices])
    missing = np.array([track[i].pop("needs_pose", False) for i in indices])
    poses[(~observed[indices] & near[indices]) | missing] = np.nan
    stable, _ = stabilize_pose_sequence(poses, correct_sides=False)
    poses[near[indices]] = stable[near[indices]]
    headings = smooth_heading(torso_heading(poses))
    for k in range(len(indices)):
        dancer = track[indices[k]]
        dancer["pose_3d"] = poses[k].round(4).tolist()
        dancer["heading"] = round(float(headings[k]), 4)


def place_observation(dancer: dict, matrix: np.ndarray, stage: dict) -> None:
    x, y = project_uv(*dancer["foot_uv"], matrix)
    dancer["x"] = float(np.clip(x, -stage["width_m"] / 2, stage["width_m"] / 2))
    dancer["y"] = float(np.clip(y, 0, stage["depth_m"]))


def apply_anchors(doc: dict, source: Path, manual: Path, corrections: dict, matches: dict) -> None:
    raw = json.loads((source.parent / "raw_tracks.json").read_bytes())["frames"]
    boxes = load_keyframe_labels(manual)
    for i, observations in corrections.items():
        boxes.setdefault(int(i), {}).update({d["member"]: d["bbox"] for d in observations if d["member"]})
    labels, report = resolve_labels(boxes, raw)
    if report["dropped"]:
        raise ValueError(f"{manual}: {report}")
    fps = doc["video"]["fps"]
    matrix = np.array(doc["stage"]["homography"]["matrix"])
    frames = doc["frames"]
    changed = defaultdict(lambda: np.zeros(len(frames), dtype=bool))
    for i, anchors in anchored_detections(raw, labels, matches).items():
        dancers = frames[i]["dancers"]
        slots = {d["member_id"]: j for j, d in enumerate(dancers)}
        boxes = {tuple(d["bbox"]): j for j, d in enumerate(dancers) if d["visible"] and not d["occluded"]}
        cost = np.ones((len(dancers), len(dancers))) - np.eye(len(dancers))
        for member, (_, det) in anchors.items():
            match = boxes.get(tuple(det["bbox"]))
            if match is not None:
                cost[slots[member], match] = -100
        rows, cols = linear_sum_assignment(cost)
        original = dancers.copy()
        for row, col in zip(rows, cols):
            if row == col:
                continue
            dest, src = original[row], original[col]
            member = dest["member_id"]
            replacement = {**src, "track_id": dest["track_id"], "member_id": member}
            if not src["occluded"] and cost[row, col] < 0:
                place_observation(replacement, matrix, doc["stage"])
            elif cost[row, col] > 0:
                replacement["occluded"] = True
            dancers[row] = replacement
            changed[member][i] = True
        for member, (offset, det) in anchors.items():
            dancer = dancers[slots[member]]
            if not dancer["visible"] or tuple(det["bbox"]) in boxes:
                continue
            if not dancer["occluded"] and offset:
                continue
            if offset > fps or (offset and det["confidence"] < 0.65):
                continue
            dancer.update({key: det[key] for key in ("bbox", "foot_uv", "keypoints", "confidence")})
            dancer.update(occluded=False, partial=True, needs_pose=True)
            place_observation(dancer, matrix, doc["stage"])
            changed[member][i] = True
    for member, mask in changed.items():
        track = [next(d for d in frame["dancers"] if d["member_id"] == member) for frame in frames]
        repair_path(track, mask, fps)
    print(manual.name, {m: int(mask.sum()) for m, mask in changed.items()}, flush=True)


def apply_support(doc: dict, labels: dict) -> None:
    matrix = np.array(doc["stage"]["homography"]["matrix"])
    frames = doc["frames"]
    center = labels["frame"]
    radius = round(doc["video"]["fps"] * 0.6)
    shifts = {}
    for dancer in frames[center]["dancers"]:
        member = dancer["member_id"]
        if member in labels["support"]:
            x, y = project_uv(*labels["support"][member], matrix)
            width = doc["stage"]["width_m"]
            if not -width / 2 <= x <= width / 2:
                x = dancer["x"]
            standing = support_offset(dancer["pose_3d"]) if dancer.get("anchor") == "hips" else (0.0, 0.0)
            shifts[member] = float(x - dancer["x"] - standing[0]), float(y - dancer["y"] - standing[1])
    for i in range(max(0, center - radius), min(len(frames), center + radius + 1)):
        weight = float(0.5 + 0.5 * np.cos(np.pi * (i - center) / radius))
        for dancer in frames[i]["dancers"]:
            if dancer["member_id"] in shifts and dancer["visible"]:
                dx, dy = shifts[dancer["member_id"]]
                dancer["x"] += weight * dx
                dancer["y"] += weight * dy
