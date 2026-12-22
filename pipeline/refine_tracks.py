import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from anchor_tracks import apply_anchors, apply_support, place_observation, repair_path
from export_web import POSE_SCALE, build_compact
from src.ikizulive_pipeline.label_remap import _iou
from src.ikizulive_pipeline.reconstruct import SongEvidence, claim_hidden, hide_strays, member_tracks, rebuild_bodies, rebuild_hidden_poses, rebuild_stage, steady_poses
from src.ikizulive_pipeline.pose_kinematics import (
    BONES, BONE_INDEX, KNEES, LR_SWAP_RATIO, clamp_hinges, mirror_permutation,
    smooth_heading, torso_frame, torso_heading, unit,
)

COCO_TO_H36M = [11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
CHAINS = [(0, 2, 4), (1, 3, 5), (6, 8, 10), (7, 9, 11)]


def appearance_matches(source: Path) -> dict:
    raw = json.loads((source.parent / "raw_tracks.json").read_bytes())["frames"]
    path = source.parent / f"member_prototypes.{source.parent.name}.json"
    prototypes = json.loads(path.read_bytes())["prototypes"]
    colors = np.array([p["bib_lab"] + [0.4 * p["pants_luma"]] for p in prototypes])
    tracks = {}
    for i, frame in enumerate(raw):
        for d in frame["detections"]:
            tracks.setdefault(d["track_id"], []).append((i, d))
    matches = {}
    for track in tracks.values():
        if len(track) < 5:
            continue
        samples = np.array([d["bib_lab"] + [0.4 * d["pants_luma"]] for _, d in track])
        dist = np.linalg.norm(samples[:, None] - colors, axis=2)
        best, second = np.partition(dist, 1, axis=1)[:, :2].T
        votes = (dist == best[:, None]) & ((best < 23) & (second - best > 6))[:, None]
        indices = np.array([i for i, _ in track])
        for run in np.split(np.arange(len(track)), np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) < 5:
                continue
            counts = uniform_filter1d(votes[run].astype(float), 31, axis=0, mode="constant") * 31
            winner = counts.argmax(axis=1)
            support = counts.max(axis=1)
            for j in np.flatnonzero((support > 4.5) & (support > 0.85 * counts.sum(axis=1))):
                i, d = track[run[j]]
                member = prototypes[winner[j]]["member_id"]
                key = (i, member)
                matches[key] = None if key in matches else d
    return matches


def recover_observations(doc: dict, secondary: dict, matches: dict) -> None:
    if doc["video"] != secondary["video"]:
        raise ValueError("Video metadata mismatch")
    matrix = np.array(doc["stage"]["homography"]["matrix"])
    tracks = {}
    for i, (frame, other) in enumerate(zip(doc["frames"], secondary["frames"], strict=True)):
        visible = [d for d in frame["dancers"] if d["visible"] and not d["occluded"]]
        observed = {d["member_id"]: d for d in other["dancers"] if d["visible"] and not d["occluded"]}
        for d in frame["dancers"]:
            track, changes = tracks.setdefault(d["member_id"], ([], []))
            track.append(d)
            changes.append(False)
            if not d["visible"] or not d["occluded"]:
                continue
            options = (matches.get((i, d["member_id"])), observed.get(d["member_id"]))
            alt = next((a for a in options if a and a["confidence"] >= 0.75
                        and _iou(d["bbox"], a["bbox"]) >= 0.2
                        and all(_iou(v["bbox"], a["bbox"]) <= 0.4 for v in visible)), None)
            if alt is None:
                continue
            d.update({k: alt[k] for k in ("bbox", "keypoints", "foot_uv", "confidence", "anchor") if k in alt})
            if alt.get("pose_3d"):
                d["pose_3d"] = alt["pose_3d"]
            else:
                d["needs_pose"] = True
            d.update(occluded=False, partial=True)
            place_observation(d, matrix, doc["stage"])
            visible.append(d)
            changes[-1] = True
    for track, changes in tracks.values():
        if any(changes):
            repair_path(track, np.array(changes), doc["video"]["fps"])


def reject_misidentifications(doc: dict, rejected: dict, corrections: dict) -> None:
    tracks = {}
    for frame, labels in rejected.items():
        for member, box in labels.items():
            if member not in tracks:
                track = [next(d for d in f["dancers"] if d["member_id"] == member) for f in doc["frames"]]
                tracks[member] = track, np.zeros(len(track), dtype=bool)
            track, changed = tracks[member]
            center = int(frame)
            if track[center]["bbox"] != box or track[center]["occluded"]:
                continue
            for direction in (-1, 1):
                previous = box
                for offset in range(round(doc["video"]["fps"] / 2)):
                    i = center + offset * direction
                    if not 0 <= i < len(track):
                        break
                    d = track[i]
                    if not d["visible"] or (offset and d["occluded"]) or _iou(previous, d["bbox"]) < 0.7:
                        break
                    if any(r["member"] == member for r in corrections.get(str(i), [])):
                        break
                    previous = d["bbox"]
                    d["occluded"] = True
                    changed[i] = True
    for track, changed in tracks.values():
        if changed.any():
            repair_path(track, changed, doc["video"]["fps"])


def constrain_export(pose: np.ndarray, lengths: np.ndarray) -> None:
    packed = np.rint(pose.round(4) * POSE_SCALE) / POSE_SCALE
    bones = np.stack([packed[:, c] - packed[:, p] for p, c in BONES], axis=1)
    directions = unit(bones)
    _, forward = torso_frame(directions, np.median(np.linalg.norm(bones, axis=2), axis=0))
    limited = clamp_hinges(directions, forward)
    for _, lower in KNEES:
        j = BONE_INDEX[lower]
        mask = np.linalg.norm(limited[:, j] - directions[:, j], axis=1) > 0.02
        parent, child = lower
        pose[mask, child] = packed[mask, parent] + limited[mask, j] * lengths[mask, j, None]


def repair_reversals(pose: np.ndarray, track: list[dict]) -> None:
    keep = np.linalg.norm(pose[1:] - pose[:-1], axis=2).sum(axis=1)
    swap = np.linalg.norm(pose[1:, mirror_permutation()] - pose[:-1], axis=2).sum(axis=1)
    span = pose[:, 11] - pose[:, 14]
    for start in np.flatnonzero(swap < keep * LR_SWAP_RATIO) + 1:
        d = track[start]
        left, right = d["keypoints"][5:7]
        if d["occluded"] or min(left[2], right[2]) < 0.5 or (left[0] - right[0]) * span[start, 0] >= 0:
            continue
        stop = min(start + 12, len(track))
        aligned = np.flatnonzero(unit(span[start:stop]) @ unit(span[start - 1]) > 0.8)
        if not len(aligned) or aligned[0] == 0:
            continue
        end = start + aligned[0]
        section = pose[start - 1:end + 1].copy()
        edges = np.stack([section[[0, -1], c] - section[[0, -1], p] for p, c in BONES], axis=1)
        directions = unit(np.linspace(*unit(edges), len(section)))
        lengths = np.linalg.norm(edges, axis=2).mean(axis=0)
        section[:, 0] = np.linspace(section[0, 0], section[-1, 0], len(section))
        for j, (parent, child) in enumerate(BONES):
            section[:, child] = section[:, parent] + directions[:, j] * lengths[j]
        pose[start:end] = section[1:-1]
        headings = smooth_heading(torso_heading(pose))
        for i in range(max(0, start - 6), min(len(track), end + 6)):
            track[i]["heading"] = float(headings[i])
        print("Repaired side reversal", d["member_id"], start, end, flush=True)


def refine_track(track: list[dict]) -> tuple[float, float, int]:
    pose = np.array([d["pose_3d"] for d in track])
    repair_reversals(pose, track)
    keypoints = np.array([d["keypoints"] for d in track])[:, 5:]
    observed = np.array([not d["occluded"] for d in track])
    confidence = np.clip((keypoints[:, :, 2] - 0.5) * 2, 0, 1) * observed[:, None]
    joints = pose[:, COCO_TO_H36M]
    pixels = keypoints[:, :, :2] * [1, -1]
    centered = pixels - pixels[:, 6:8].mean(axis=1, keepdims=True)
    projected = joints[:, :, :2] - joints[:, 6:8, :2].mean(axis=1, keepdims=True)
    weights = confidence * confidence[:, 6:8].min(axis=1, keepdims=True)
    numerator = np.sum(projected * centered * weights[:, :, None], axis=(1, 2))
    denominator = np.sum(projected ** 2 * weights[:, :, None], axis=(1, 2))
    scale = gaussian_filter1d(numerator, 2) / np.maximum(gaussian_filter1d(denominator, 2), 1e-6)
    valid = scale > 0
    target = centered / np.maximum(scale[:, None, None], 1e-6)
    delta = target - projected
    trust = weights * valid[:, None] / (1 + (np.linalg.norm(delta, axis=2) / 0.18) ** 4)
    correction = gaussian_filter1d(delta * trust[:, :, None], 0.85, axis=0)
    original = joints.copy()
    for chain in CHAINS:
        for parent, child in zip(chain, chain[1:]):
            bone = original[:, child] - original[:, parent]
            length = np.linalg.norm(bone, axis=1, keepdims=True)
            direction = original[:, child] - joints[:, parent]
            direction[:, :2] += correction[:, child] * observed[:, None]
            norm = np.linalg.norm(direction, axis=1, keepdims=True)
            fitted = np.where(norm > 1e-6, direction * length / np.maximum(norm, 1e-6), bone)
            joints[:, child] = joints[:, parent] + fitted
            assert np.allclose(np.linalg.norm(fitted, axis=1), length[:, 0])
    pose[:, COCO_TO_H36M] = joints
    bones = np.stack([pose[:, c] - pose[:, p] for p, c in BONES], axis=1)
    lengths = np.linalg.norm(bones, axis=2)
    directions = unit(bones)
    _, forward = torso_frame(directions, np.median(lengths, axis=0))
    limited = clamp_hinges(directions, forward)
    for index, (parent, child) in enumerate(BONES):
        pose[:, child] = pose[:, parent] + limited[:, index] * lengths[:, index, None]
    constrain_export(pose, lengths)
    mask = (weights > 0.5) & valid[:, None]
    mask[:, [0, 1, 6, 7]] = False
    shift = pose[:, COCO_TO_H36M, :2] - original[:, :, :2]
    residuals = np.stack([
        (np.linalg.norm(residual, axis=2) * scale[:, None])[mask]
        for residual in (delta, delta - shift)
    ])
    for dancer, points in zip(track, pose.round(4).tolist()):
        dancer["pose_3d"] = points
    return *residuals.sum(axis=1), residuals.shape[1]


def refine_poses(doc: dict, source: Path) -> None:
    tracks = {}
    for frame in doc["frames"]:
        for dancer in frame["dancers"]:
            if dancer["visible"] and dancer.get("pose_3d"):
                tracks.setdefault(dancer["track_id"], []).append(dancer)
    scores = [refine_track(track) for track in tracks.values()]
    if any(after >= before for before, after, n in scores if n and before > 0):
        raise ValueError(f"No improvement for at least one track in {source}")
    before, after, count = np.sum(scores, axis=0)
    if not count:
        raise ValueError(f"No measurable joints in {source}")
    print(source.stem, int(count), round(before / count, 2), round(after / count, 2), flush=True)


def refine_song(source: Path, target: Path, secondary: Path | None, appearance: Path | None = None) -> None:
    doc = json.loads(source.read_bytes())
    current = json.loads(target.read_bytes())
    manual = Path(__file__).parent / "manual_keyframes" / target.name
    corrections = json.loads((Path(__file__).parent / "reference/accuracy.json").read_bytes())
    reference = Path(__file__).parent / "reference"
    reviewed = json.loads((reference / "holdout.json").read_bytes()).get(target.stem, {})
    corrections.setdefault(target.stem, {}).update(reviewed)
    returns = json.loads((reference / "returns.json").read_bytes()).get(target.stem, {})
    for frame, labels in returns.items():
        corrections[target.stem].setdefault(frame, []).extend(
            {"member": member, "bbox": box} for member, box in labels.items()
        )
    matches = appearance_matches(source)
    if manual.exists() or target.stem in corrections:
        apply_anchors(doc, source, manual, corrections.get(target.stem, {}), matches)
    if secondary:
        recover_observations(doc, json.loads(secondary.read_bytes()), matches)
    rejected = json.loads((reference / "rejected_returns.json").read_bytes()).get(target.stem, {})
    reject_misidentifications(doc, rejected, corrections[target.stem])
    evidence = None
    if appearance and secondary:
        evidence = SongEvidence(source.parent, secondary.parent, appearance, appearance.with_name(f"{target.stem}.bibs.json"))
        homography = json.loads((source.parent / "homography.json").read_bytes())
        locked = {}
        for frame, rows in corrections[target.stem].items():
            for row in rows:
                locked.setdefault(row["member"], set()).add(int(frame))
        strays = hide_strays(doc, evidence, homography, locked)
        claimed = claim_hidden(doc, evidence, rejected)
        late = hide_strays(doc, evidence, homography, locked)
        for member, track in member_tracks(doc).items():
            changed = strays[member] | claimed[member] | late[member]
            if changed.any():
                repair_path(track, changed, doc["video"]["fps"])
        print(target.stem, "strays", {m: int(v.sum()) for m, v in strays.items()}, "late", {m: int(v.sum()) for m, v in late.items() if v.any()}, flush=True)
        print(target.stem, "claimed", {m: int(v.sum()) for m, v in claimed.items()}, flush=True)
        print(target.stem, "hidden poses", rebuild_hidden_poses(doc), flush=True)
    refine_poses(doc, source)
    if evidence:
        print(target.stem, "steadied poses", steady_poses(doc), flush=True)
        rebuild_stage(doc, evidence, homography)
    support = json.loads((reference / "landmarks.json").read_bytes()).get(target.stem)
    if support:
        apply_support(doc, support)
    stationary = json.loads((reference / "stationary.json").read_bytes()).get(target.stem, [])
    for section in stationary:
        start, end = section["start"], section["end"]
        for member in section["members"]:
            track = [next(d for d in f["dancers"] if d["member_id"] == member) for f in doc["frames"]]
            depth = track[start]["y"]
            limit = 4.35 / doc["video"]["fps"]
            for i in range(start + 1, len(track)):
                if i > end:
                    dx = track[i]["x"] - track[i - 1]["x"]
                    dy = max(0, limit ** 2 - dx ** 2) ** 0.5
                    if abs(track[i]["y"] - depth) <= dy:
                        break
                    depth += float(np.clip(track[i]["y"] - depth, -dy, dy))
                track[i]["y"] = depth
    if evidence:
        rebuild_bodies(doc, evidence, homography)
    compact = build_compact(doc)
    for key in ("video", "stage", "roster", "frame_count", "format", "track_member_map"):
        if current[key] != compact[key]:
            raise ValueError(f"{source}: incompatible {key}")
    current["tracks"] = compact["tracks"]
    for track in current["tracks"]:
        track["confirmed"] = [
            int(i) for i, rows in corrections[target.stem].items()
            if any(row["member"] == track["member"] and any(
                d["member_id"] == track["member"] and not d["occluded"] and d["bbox"] == row["bbox"]
                for d in doc["frames"][int(i)]["dancers"]
            ) for row in rows)
        ]
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    temp.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("songs", type=Path)
    parser.add_argument("--song")
    parser.add_argument("--secondary", type=Path)
    parser.add_argument("--appearance", type=Path)
    args = parser.parse_args()
    for entry in json.loads((args.songs / "index.json").read_bytes()):
        song = entry["id"]
        if args.song and song != args.song:
            continue
        path = Path(song) / f"{song}.formation.json"
        refine_song(args.source / path, args.songs / f"{song}.json", args.secondary and args.secondary / path,
                    args.appearance and args.appearance / f"{song}.appearance.npz")


if __name__ == "__main__":
    main()
