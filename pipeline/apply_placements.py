import argparse
import json
import math
from pathlib import Path

import numpy as np

from compact_tracks import decode_track, encode_track
from src.ikizulive_pipeline.video_camera import COCO_BODY, H36M_BODY, fit_camera, project

SWAP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
GUESS = 0.35
SAMPLE_EVERY = 97
NECK, HEAD_TOP = 9, 10


def song_camera(tracks: dict[str, list[dict | None]]) -> tuple[dict, float]:
    points, pixels = [], []
    for frames in tracks.values():
        for d in frames[200:-400:SAMPLE_EVERY]:
            if not d or d["occluded"] or d["partial"] or not d.get("pose_3d") or d["anchor"] != "hips":
                continue
            for c, h in zip(COCO_BODY, H36M_BODY):
                if d["keypoints"][c][2] > 0.6:
                    x, y, z = d["pose_3d"][h]
                    points.append([d["x"] + x, d["y"] - z, y + d["z"]])
                    pixels.append(d["keypoints"][c][:2])
    return fit_camera(np.array(points), np.array(pixels))


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def borrow(d: dict, mirror: bool, turn: bool) -> tuple[np.ndarray, float]:
    pose, heading = np.array(d["pose_3d"]), d["heading"]
    if mirror:
        pose, heading = pose[SWAP] * [-1, 1, 1], math.pi - heading
    if turn:
        pose, heading = pose * [-1, 1, -1], heading + math.pi
    return pose, wrap(heading)


def redraw(d: dict, x: float, y: float, z: float, pose: np.ndarray, heading: float, camera: dict) -> dict:
    world = np.stack([x + pose[:, 0], y - pose[:, 2], pose[:, 1] + z], 1)
    side = (world[11] - world[14]) / max(1e-6, np.linalg.norm(world[11] - world[14]))
    face = world[NECK] + (world[HEAD_TOP] - world[NECK]) * 0.5
    joints = np.zeros((17, 3))
    joints[:5] = [face, face + side * 0.03, face - side * 0.03, face + side * 0.07, face - side * 0.07]
    joints[COCO_BODY] = world[H36M_BODY]
    uv = project(camera, joints)
    foot = project(camera, np.array([[x, y, 0.0]]))[0]
    low, high = uv.min(0) - 12, uv.max(0) + 12
    return {**d, "x": x, "y": y, "z": z, "occluded": True, "partial": False, "visible": True, "pose_stable": True, "is_airborne": z > 0.04,
            "anchor": "hips", "heading": heading, "bbox": [*low, *high], "foot_uv": list(foot),
            "keypoints": [[u, v, GUESS] for u, v in uv], "pose_3d": pose.tolist()}


def place(tracks: dict[str, list[dict | None]], spec: dict, camera: dict) -> None:
    target = tracks[spec["member"]]
    first, last = spec["frames"]
    fade = spec["fade"]
    source = tracks[spec["like"]]
    keys = np.array(spec["path"], float) if "path" in spec else None
    for f in range(first, last):
        d, other = target[f], source[spec.get("pose_frame", f)]
        pose, heading = borrow(other, spec.get("mirror", False), spec.get("turn", False))
        x, y = ([np.interp(f, keys[:, 0], keys[:, i]) for i in (1, 2)] if keys is not None else (-other["x"], other["y"]))
        z = 0.0 if "pose_frame" in spec else other["z"]
        t = min(1.0, (last - f) / fade)
        keep = t * t * (3 - 2 * t)
        pose = keep * pose + (1 - keep) * np.array(d["pose_3d"])
        heading = d["heading"] + keep * wrap(heading - d["heading"])
        target[f] = redraw(d, *(keep * a + (1 - keep) * b for a, b in ((x, d["x"]), (y, d["y"]), (z, d["z"]))), pose, wrap(heading), camera)


def main() -> None:
    parser = argparse.ArgumentParser(description="Store each song's fitted video camera and apply hand-checked placements of hidden dancers")
    parser.add_argument("songs", type=Path)
    parser.add_argument("--placements", type=Path, default=Path(__file__).parent / "reference" / "placements.json")
    args = parser.parse_args()
    placements = json.loads(args.placements.read_bytes())
    for entry in json.loads((args.songs / "index.json").read_bytes()):
        path = args.songs / f"{entry['id']}.json"
        doc = json.loads(path.read_bytes())
        tracks = {t["member"]: decode_track(t, doc["frame_count"]) for t in doc["tracks"]}
        assert all(encode_track(tracks[t["member"]]) == t["data"] for t in doc["tracks"]), "tracks must survive a round trip"
        camera, error = song_camera(tracks)
        doc["video"]["camera"] = camera
        for spec in placements.get(entry["id"], []):
            place(tracks, spec, camera)
        changed = {spec["member"] for spec in placements.get(entry["id"], [])}
        for track in doc["tracks"]:
            if track["member"] in changed:
                track["data"] = encode_track(tracks[track["member"]])
        path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        print(entry["id"], "camera", camera, "median miss px", round(error, 1), "placed", sorted(changed), flush=True)


if __name__ == "__main__":
    main()
