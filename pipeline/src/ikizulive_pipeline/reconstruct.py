from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .body_tracks import complete_body
from .claim_tracklets import DUPLICATE_DISTANCE, Candidate, claim, frame_candidates, torso_center
from .occlusion_geometry import Projector, iou
from .occlusion_placement import place_hidden_behind
from .pose_kinematics import smooth_heading, torso_heading
from .stage_path import bib_torso, foot_observation, solve_stage_path, stage_noise
from .unison_pose import fill_hidden_poses, steady_pose

DETECTOR, EXTRA, MESH, WIDE = 0, 1, 2, 3
REJECT_IOU = 0.6
HIDDEN_LOOSE_M = 1.5
EVIDENCE_REACH = 8
TORSO_JOINTS = [1, 4, 11, 14]
ANKLE_JOINTS = [3, 6]
MIN_SLIVER = 0.15
STEADY_REACH = 6
STEADY_VOTES = 5
STEADY_BASE_PX = 15.0
STEADY_PX_PER_FRAME = 8.0
HIDDEN_PLACED_M = 0.3
CLAIM_KEYS = ("bbox", "foot_uv", "keypoints", "confidence")


class SongEvidence:
    def __init__(self, primary: Path, secondary: Path, appearance: Path, bibs: Path | None = None):
        raw = json.loads((primary / "raw_tracks.json").read_bytes())["frames"]
        self.mesh = [f["detections"] for f in json.loads((secondary / "raw_tracks.json").read_bytes())["frames"]]
        self.mesh_shape = [np.array([[*torso_center(m), m["bbox"][3] - m["bbox"][1]] for m in frame]).reshape(-1, 3) for frame in self.mesh]
        table = np.load(appearance)
        self.members = table["members"].tolist()
        self.rows: list[list] = [[] for _ in raw]
        for frame, source, index, logits in zip(table["frame"].tolist(), table["source"].tolist(), table["index"].tolist(), table["logits"].astype(float)):
            if source == MESH:
                detection = self.mesh[frame][index]
            else:
                detection = raw[frame]["detections" if source == DETECTOR else "extra_detections"][index]
            self.rows[frame].append((source, detection, logits))

        extra = appearance.with_name(appearance.name.replace(".appearance.", ".wide."))
        if extra.exists():
            wide = np.load(extra)
            if wide["members"].tolist() != self.members:
                raise ValueError(f"{extra}: member order differs")
            for frame, row, logits in zip(wide["frame"].tolist(), wide["wide"], wide["logits"].astype(float)):
                self.rows[frame].append((WIDE, _wide_detection(row), logits))
        self.bibs = {}
        if bibs and bibs.exists():
            found = json.loads(bibs.read_bytes())
            self.bibs = steady_hits({(row[0], found["members"][row[1]]): row[2:] for row in found["found"]})

    def mesh_for(self, frame: int, dancer: dict) -> np.ndarray | None:
        shape = self.mesh_shape[frame]
        if not len(shape):
            return None
        height = dancer["bbox"][3] - dancer["bbox"][1]
        distance = np.linalg.norm(shape[:, :2] - torso_center(dancer), axis=1) / np.maximum(height, shape[:, 2])
        nearest = int(distance.argmin())
        if distance[nearest] > DUPLICATE_DISTANCE:
            return None
        return np.asarray(self.mesh[frame][nearest]["keypoints"], float)[:, :2]


def steady_hits(hits: dict[tuple[int, str], list]) -> dict[tuple[int, str], list]:
    kept = {}
    hits = {key: hit for key, hit in hits.items() if hit[7] >= MIN_SLIVER}
    for (frame, member), hit in hits.items():
        agree = 0
        for i in range(frame - STEADY_REACH, frame + STEADY_REACH + 1):
            other = hits.get((i, member)) if i != frame else None
            agree += other is not None and np.hypot(other[1] - hit[1], other[2] - hit[2]) < STEADY_BASE_PX + STEADY_PX_PER_FRAME * abs(i - frame)
        if agree >= STEADY_VOTES:
            kept[(frame, member)] = hit
    return kept


def _wide_detection(row: np.ndarray) -> dict:
    keypoints = row[5:].reshape(17, 3)
    ankles = keypoints[[15, 16]]
    good = ankles[:, 2] > 0.3
    foot = ankles[good, :2].mean(0) if good.any() else np.array([(row[0] + row[2]) / 2, row[3]])
    return {"bbox": [round(float(v), 1) for v in row[:4]], "confidence": round(float(row[4]), 4),
            "foot_uv": foot.round(1).tolist(), "keypoints": keypoints.round(2).tolist()}


def member_tracks(doc: dict) -> dict[str, list[dict]]:
    tracks: dict[str, list[dict]] = {}
    for frame in doc["frames"]:
        for dancer in frame["dancers"]:
            tracks.setdefault(dancer["member_id"], []).append(dancer)
    return tracks


def _block_rejected(candidates: dict[int, list[Candidate]], rejected: dict, members: list[str], reach: int) -> None:
    for frame, labels in rejected.items():
        for member, box in labels.items():
            for i in range(int(frame) - reach, int(frame) + reach + 1):
                for candidate in candidates.get(i, []):
                    if any(iou(d["bbox"], box) > REJECT_IOU for d in candidate.detections.values()):
                        candidate.log_probability[members.index(member)] = -50.0


def claim_hidden(doc: dict, evidence: SongEvidence, rejected: dict) -> dict[str, np.ndarray]:
    tracks = member_tracks(doc)
    members = evidence.members
    candidates = {}
    for i, frame in enumerate(doc["frames"]):
        if any(d["visible"] and d["occluded"] for d in frame["dancers"]):
            labelled = [d for d in frame["dancers"] if d["visible"] and not d["occluded"]]
            candidates[i] = frame_candidates(i, evidence.rows[i], labelled, [])
    _block_rejected(candidates, rejected, members, round(doc["video"]["fps"] / 2))
    changed = {}
    for member, nodes in claim(tracks, candidates, members).items():
        mask = np.zeros(len(doc["frames"]), bool)
        for node in nodes:
            dancer = tracks[member][node.frame]
            dancer.update({key: node.best[key] for key in CLAIM_KEYS})
            dancer.update(occluded=False, partial=True, needs_pose=True)
            mask[node.frame] = True
        changed[member] = mask
    return changed


def rebuild_stage(doc: dict, evidence: SongEvidence, homography: dict) -> None:
    projector = Projector(homography["image_points"], homography["stage_points"])
    fps = doc["video"]["fps"]
    half, depth = doc["stage"]["width_m"] / 2, doc["stage"]["depth_m"]
    _solve_paths(doc, evidence, projector, fps, half, depth, HIDDEN_LOOSE_M)
    seen_paths = {m: np.array([[d["x"], d["y"]] for d in track]) for m, track in member_tracks(doc).items()}
    place_hidden_behind(doc, projector, fps)
    for member, track in member_tracks(doc).items():
        found = np.array([(i, member) in evidence.bibs for i in range(len(track))], float)
        trust = np.clip(1.5 * gaussian_filter1d(maximum_filter1d(found, 2 * EVIDENCE_REACH + 1), EVIDENCE_REACH / 2), 0, 1)
        for i, d in enumerate(track):
            if d["visible"] and d["occluded"] and trust[i] > 0:
                d["x"], d["y"] = (float(v) for v in trust[i] * seen_paths[member][i] + (1 - trust[i]) * np.array([d["x"], d["y"]]))
    _solve_paths(doc, evidence, projector, fps, half, depth, HIDDEN_PLACED_M)


def torso_rise(dancer: dict) -> np.ndarray:
    pose = np.asarray(dancer["pose_3d"], float)
    torso, ankles = pose[TORSO_JOINTS, :2].mean(0), pose[ANKLE_JOINTS, :2].mean(0)
    return np.array([torso[0] - ankles[0], -torso[1]])


def _solve_paths(doc: dict, evidence: SongEvidence, projector: Projector, fps: float, half: float, depth: float, hidden_noise: float) -> None:
    for member, track in member_tracks(doc).items():
        active = np.array([i for i, d in enumerate(track) if d["visible"]])
        if len(active) < 4:
            continue
        rows = [track[i] for i in active]
        visible = np.array([not d["occluded"] for d in rows])
        if not visible.any():
            continue
        prior = np.array([[d["x"], d["y"]] for d in rows])
        feet = projector.image(prior)
        scale = np.linalg.norm(projector.image(prior + [0.5, 0]) - projector.image(prior - [0.5, 0]), axis=1)
        noise = np.ones((len(rows), 2))
        seen = visible.copy()
        for k, (i, d) in enumerate(zip(active, rows)):
            if visible[k]:
                points = np.asarray(d["keypoints"], float)
                feet[k], pixels = foot_observation(points[:, :2], points[:, 2], evidence.mesh_for(int(i), d), d["foot_uv"])
                noise[k] = pixels / 2, pixels
            elif (int(i), member) in evidence.bibs:
                torso, noise[k] = bib_torso(evidence.bibs[(int(i), member)], scale[k])
                feet[k] = torso - torso_rise(d) * scale[k]
                seen[k] = True
        path = solve_stage_path(projector.stage(feet), stage_noise(projector.to_stage, feet, noise), seen, visible, prior, fps, hidden_noise)
        path[:, 0] = np.clip(path[:, 0], -half, half)
        path[:, 1] = np.clip(path[:, 1], 0, depth)
        for d, (x, y) in zip(rows, path):
            d["x"], d["y"] = round(float(x), 4), round(float(y), 4)


def rebuild_hidden_poses(doc: dict) -> dict:
    tracks = member_tracks(doc)
    active = [i for i in range(len(doc["frames"])) if all(t[i]["visible"] and t[i].get("pose_3d") for t in tracks.values())]
    if not active:
        return {}
    window = range(active[0], active[-1] + 1)
    poses = {m: np.array([t[i].get("pose_3d") or np.zeros((17, 3)) for i in window], float) for m, t in tracks.items()}
    seen = {m: np.array([bool(t[i]["visible"] and not t[i]["occluded"] and t[i].get("pose_3d")) for i in window]) for m, t in tracks.items()}
    complete, stats = fill_hidden_poses(poses, seen)
    for member, track in tracks.items():
        heading = smooth_heading(torso_heading(complete[member]))
        for k, i in enumerate(window):
            if track[i]["visible"] and track[i]["occluded"]:
                track[i]["pose_3d"] = complete[member][k].round(4).tolist()
                track[i]["heading"] = round(float(heading[k]), 4)
    return stats


def steady_poses(doc: dict) -> dict[str, int]:
    changed = {}
    for member, track in member_tracks(doc).items():
        rows = [d for d in track if d["visible"] and d.get("pose_3d")]
        if len(rows) < 4:
            continue
        pose, count = steady_pose(np.array([d["pose_3d"] for d in rows], float))
        changed[member] = count
        if not count:
            continue
        heading = smooth_heading(torso_heading(pose))
        for d, joints, angle in zip(rows, pose.round(4).tolist(), heading):
            d["pose_3d"], d["heading"] = joints, round(float(angle), 4)
    return changed


def rebuild_bodies(doc: dict, evidence: SongEvidence, homography: dict) -> None:
    projector = Projector(homography["image_points"], homography["stage_points"])
    fps = doc["video"]["fps"]
    for track in member_tracks(doc).values():
        active = [i for i, d in enumerate(track) if d["visible"] and d.get("pose_3d")]
        if len(active) < 4:
            continue
        rows = [track[i] for i in active]
        seen = np.array([not d["occluded"] for d in rows])
        keypoints = np.array([d["keypoints"] for d in rows], float)
        conf = np.where(seen[:, None], keypoints[:, :, 2], 0.0)
        mesh = np.zeros((len(rows), 17, 2))
        for k, (i, d) in enumerate(zip(active, rows)):
            found = evidence.mesh_for(i, d) if seen[k] else None
            if found is not None:
                mesh[k] = found
        pose = np.array([d["pose_3d"] for d in rows], float)
        stage = np.array([[d["x"], d["y"]] for d in rows])
        ground = projector.image(stage)
        scale = np.linalg.norm(projector.image(stage + [0.5, 0]) - projector.image(stage - [0.5, 0]), axis=1)
        root = ground - np.c_[np.zeros(len(rows)), scale * pose[:, 0, 1]]
        torso, trust = np.zeros((len(rows), 2)), np.zeros(len(rows))
        for k, (i, d) in enumerate(zip(active, rows)):
            hit = None if seen[k] else evidence.bibs.get((i, d["member_id"]))
            if hit:
                torso[k], spread = bib_torso(hit, scale[k])
                trust[k] = min(1.0, (0.08 * scale[k] / spread[0]) ** 2)
        points, state, _ = complete_body(keypoints[:, :, :2], conf, mesh, np.abs(mesh).sum((1, 2)) > 0, pose, scale, root, fps, torso, trust)
        for k, d in enumerate(rows):
            d["keypoints"] = [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for (x, y), c in zip(points[k], state[k])]
            d["foot_uv"] = [round(float(v), 1) for v in points[k, 15:17].mean(0)]
            if not seen[k]:
                low, high = points[k].min(0), points[k].max(0)
                margin = 0.06 * (high[1] - low[1])
                d["bbox"] = [round(float(v), 1) for v in (low[0] - margin, low[1] - margin, high[0] + margin, high[1] + margin / 2)]
