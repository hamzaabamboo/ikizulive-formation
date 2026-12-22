import argparse
import json
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.ikizulive_pipeline.ground_contact import support_offset
from src.ikizulive_pipeline.label_remap import MIN_IOU, _iou, load_keyframe_labels, resolve_labels
from refine_tracks import COCO_TO_H36M

ROOT = Path(__file__).resolve().parents[1]
DECODE = """
import {expandCompactSong} from './web/src/lib/songLoader.ts';
import {debounceOcclusion} from './web/src/lib/formationLookup.ts';
const doc = expandCompactSong(await Bun.stdin.json());
const frames = debounceOcclusion(doc).frames;
const indices = JSON.parse(process.argv[1]);
console.log(JSON.stringify(Object.fromEntries(indices.map(i => [i,
  frames[i].dancers.filter(d => d.visible !== false)
]))));
"""


def source_points(path: Path, reference: dict) -> tuple[dict, set]:
    raw = json.loads((path / "raw_tracks.json").read_bytes())["frames"]
    manual = load_keyframe_labels(ROOT / "pipeline/manual_keyframes" / f"{path.name}.json")
    anchors = {}
    for name in ("accuracy", "holdout"):
        anchors.update(json.loads((ROOT / f"pipeline/reference/{name}.json").read_bytes())[path.name])
    for i, rows in anchors.items():
        manual.setdefault(int(i), {}).update({r["member"]: r["bbox"] for r in rows if r["member"]})
    resolved, _ = resolve_labels(manual, raw)
    seeded = {track for row in resolved.values() for track in row}
    points = {i: {tuple(d["bbox"]): d for d in raw[int(i)]["detections"]} for i in reference}
    return points, seeded


def camera(path: Path) -> np.ndarray:
    calibration = json.loads((path / "homography.json").read_bytes())
    return cv2.getPerspectiveTransform(
        np.float32(calibration["stage_points"]), np.float32(calibration["image_points"])
    )


def standing_point(dancer: dict) -> np.ndarray:
    point = np.array([dancer["x"], dancer["y"]])
    return point + support_offset(dancer["pose_3d"]) if dancer.get("anchor") == "hips" and dancer.get("pose_3d") else point


def geometry(dancer: dict, detection: dict, matrix: np.ndarray) -> tuple[float, list]:
    u, v, w = matrix @ [*standing_point(dancer), 1]
    stage = np.linalg.norm(np.array([u, v]) / w - detection["foot_uv"])
    pose = np.array(dancer["pose_3d"])[COCO_TO_H36M, :2] * [1, -1]
    pixels = np.array(detection["keypoints"])[5:]
    good = pixels[:, 2] >= 0.75
    if not good[[0, 1, 6, 7]].all():
        return float(stage), []
    torso = [0, 1, 6, 7]
    centered = pixels[:, :2] - pixels[torso, :2].mean(axis=0)
    relative = pose - pose[torso].mean(axis=0)
    scale = np.linalg.norm(centered[torso]) / max(np.linalg.norm(relative[torso]), 1e-6)
    good[torso] = False
    return float(stage), np.linalg.norm(centered - relative * scale, axis=1)[good].tolist()


def landmarks(dancers: list, labels: dict, matrix: np.ndarray) -> dict:
    members = {d["member_id"]: d for d in dancers}
    support, angles = [], []
    for name, point in labels["support"].items():
        if name not in members:
            continue
        d = members[name]
        u, v, w = matrix @ [*standing_point(d), 1]
        support.append(float(np.linalg.norm(np.array([u, v]) / w - point)))
    for name, side, x, y, u, v in labels["arms"]:
        if not members.get(name, {}).get("pose_3d"):
            continue
        pose = np.array(members[name]["pose_3d"])
        shoulder = {"left": 11, "right": 14}[side]
        dx, dy, _ = pose[shoulder + 2] - pose[shoulder]
        angle = np.arctan2(-dy, dx) - np.arctan2(v - y, u - x)
        angles.append(float(np.degrees(np.arccos(np.cos(angle)))))
    depth = Counter()
    for (a, (_, ay)), (b, (_, by)) in combinations(labels["support"].items(), 2):
        if a not in members or b not in members:
            depth["missing"] += 1
        elif ay == by:
            depth["tied"] += 1
        else:
            correct = (standing_point(members[a])[1] - standing_point(members[b])[1]) * (ay - by) < 0
            depth["correct" if correct else "wrong"] += 1
    return {"support_px": support, "arm_degrees": angles, "depth_order": depth,
            "missing_support": len(labels["support"]) - len(support),
            "missing_arms": len(labels["arms"]) - len(angles)}


def score(payload: bytes, reference: dict, points: dict, matrix: np.ndarray, seeded: set,
          threshold: float, manual: dict) -> dict:
    extra = str(manual["frame"])
    frames = json.loads(subprocess.check_output(
        ["bun", "-e", DECODE, json.dumps([*reference, extra])], input=payload, cwd=ROOT
    ))
    counts = Counter()
    groups = {"seeded": Counter(), "unseeded": Counter()}
    errors = []
    stage, limbs = [], []
    for index, labels in reference.items():
        members = {d["member_id"]: d for d in frames[index]}
        dancers = [d for d in frames[index] if not d["occluded"]]
        overlap = np.array([[_iou(label["bbox"], d["bbox"]) for d in dancers] for label in labels])
        rows, cols = linear_sum_assignment(-(overlap + (overlap >= threshold) * len(labels)))
        matches = {r: dancers[c] for r, c in zip(rows, cols) if overlap[r, c] >= threshold}
        counts["extra"] += len(dancers) - len(matches)
        for row, label in enumerate(labels):
            expected = label["member"]
            if expected in members and members[expected].get("pose_3d"):
                distance, residuals = geometry(members[expected], points[index][tuple(label["bbox"])], matrix)
                stage.append(distance)
                limbs.extend(residuals)
            actual = matches.get(row, {}).get("member_id")
            if expected is None:
                counts["uncertain"] += 1
                continue
            result = "correct" if expected == actual else "missing" if row not in matches else "wrong"
            counts[result] += 1
            track = points[index][tuple(label["bbox"])]["track_id"]
            groups["seeded" if track in seeded else "unseeded"][result] += 1
            if result != "correct":
                errors.append([index, expected, actual])
    return {"counts": dict(counts), "errors": errors, "groups": groups,
            "manual": landmarks(frames[extra], manual, matrix), "stage_px": sum(stage), "members": len(stage),
            "limb_px": sum(limbs), "joints": len(limbs)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("songs", type=Path, default=ROOT / "web/public/songs", nargs="?")
    parser.add_argument("--baseline", default="HEAD")
    parser.add_argument("--source", type=Path, default=ROOT / "data/output")
    parser.add_argument("--baseline-source", type=Path, default=ROOT / "data/output_mhmr2")
    parser.add_argument("--reference", choices=["accuracy", "holdout"], default="holdout")
    parser.add_argument("--iou", type=float, choices=[MIN_IOU, 0.5], default=0.5)
    args = parser.parse_args()
    reference = json.loads((ROOT / f"pipeline/reference/{args.reference}.json").read_bytes())
    songs = [entry["id"] for entry in json.loads((args.songs / "index.json").read_bytes())]
    if set(songs) != set(reference):
        raise ValueError("Reference and song manifest differ")
    manual = json.loads((ROOT / "pipeline/reference/landmarks.json").read_bytes())
    for song in songs:
        original = subprocess.check_output(
            ["git", "show", f"{args.baseline}:web/public/songs/{song}.json"], cwd=ROOT
        )
        current = (args.songs / f"{song}.json").read_bytes()
        points, seeded = source_points(args.source / song, reference[song])
        inputs = (seeded, args.iou, manual[song])
        print(json.dumps({"song": song, "iou": args.iou, "reference": args.reference, "purpose": "regression",
                          "baseline": score(original, reference[song], points, camera(args.baseline_source / song), *inputs),
                          "candidate": score(current, reference[song], points, camera(args.source / song), *inputs)}), flush=True)


if __name__ == "__main__":
    main()
