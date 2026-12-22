from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .body_tracks import complete_body
from .claim_tracklets import DUPLICATE_DISTANCE, Candidate, claim, frame_candidates, torso_center
from .ground_contact import (
    ANKLES, HIP_NOISE_M, POSE_DEPTH_NOISE_M, airborne_height, floor_scale, hip_ground, jump_lift, pixels_per_metre, shared_jump,
)
from .occlusion_geometry import Projector, iou
from .occlusion_placement import place_hidden_behind
from .pose_kinematics import smooth_heading, torso_heading
from .stage_path import bib_torso, lower_body, solve_stage_path, stage_noise
from .stray_sightings import believable_slivers, stray_frames
from .unison_pose import fill_hidden_poses, steady_pose

DETECTOR, EXTRA, MESH, WIDE = 0, 1, 2, 3
REJECT_IOU = 0.6
HIDDEN_LOOSE_M = 1.5
EVIDENCE_REACH = 8
TORSO_JOINTS = [1, 4, 11, 14]
MIN_SLIVER = 0.15
THIN_SLIVER = 0.35
WALL_ROW_PX = 1.5
WALL_SHARE = 0.35
WALL_HITS = 40
OWN_BIB = 0.1
STAYED_SEC = 4.0
STAYED_M = (0.35, 0.8)
STEADY_REACH = 6
STEADY_VOTES = 5
STEADY_BASE_PX = 15.0
STEADY_PX_PER_FRAME = 8.0
HIDDEN_PLACED_M = 0.3
PLACEMENT_REACH_M = (0.75, 1.5)
PLACEMENT_DEVIATION = (4.0, 1.0)
PLACEMENT_EDGE_SEC = 0.4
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
            self.bibs = steady_hits(off_the_wall({(row[0], found["members"][row[1]]): row[2:] for row in found["found"]}))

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


def off_the_wall(hits: dict[tuple[int, str], list]) -> dict[tuple[int, str], list]:
    walls = {}
    for member in {name for _, name in hits}:
        rows = np.array([hit[2] for (_, name), hit in hits.items() if name == member and hit[7] < THIN_SLIVER])
        if len(rows) < WALL_HITS:
            continue
        share = np.array([(np.abs(rows - row) <= WALL_ROW_PX).mean() for row in rows])
        if share.max() >= WALL_SHARE:
            walls[member] = rows[share.argmax()]
    return {key: hit for key, hit in hits.items()
            if hit[7] >= THIN_SLIVER or key[1] not in walls or abs(hit[2] - walls[key[1]]) > 2 * WALL_ROW_PX}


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


def hide_strays(doc: dict, evidence: SongEvidence, homography: dict, locked: dict[str, set[int]]) -> dict[str, np.ndarray]:
    projector = Projector(homography["image_points"], homography["stage_points"])
    changed = {}
    others = [{evidence.members.index(d["member_id"]): torso_center(d) for d in f["dancers"] if d["visible"] and not d["occluded"]} for f in doc["frames"]]
    for member, track in member_tracks(doc).items():
        stage = np.array([[d["x"], d["y"]] for d in track], float)
        scale = pixels_per_metre(projector, projector.image(stage))
        column = evidence.members.index(member)
        changed[member] = stray_frames(track, evidence.rows, column, scale, locked.get(member, set()), doc["video"]["fps"], others)
        for i in np.flatnonzero(changed[member]):
            track[i]["occluded"] = True
    return changed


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
    bodies = lower_bodies(doc, evidence)
    drop_unlikely_slivers(doc, evidence, projector)
    measure_jumps(doc, bodies, projector)
    _solve_paths(doc, evidence, bodies, projector, HIDDEN_LOOSE_M, straight=True)
    seen_paths = {m: np.array([[d["x"], d["y"]] for d in track]) for m, track in member_tracks(doc).items()}
    place_hidden_behind(doc, projector, fps, PLACEMENT_REACH_M, PLACEMENT_DEVIATION, round(PLACEMENT_EDGE_SEC * fps), exits=False)
    for member, track in member_tracks(doc).items():
        found = np.array([(i, member) in evidence.bibs for i in range(len(track))], float)
        trust = np.clip(1.5 * gaussian_filter1d(maximum_filter1d(found, 2 * EVIDENCE_REACH + 1), EVIDENCE_REACH / 2), 0, 1)
        known = np.array([d["visible"] and not d["occluded"] for d in track]) | (found > 0)
        trust = np.maximum(trust, stayed_put(known, seen_paths[member], fps))
        for i, d in enumerate(track):
            if d["visible"] and d["occluded"] and trust[i] > 0:
                d["x"], d["y"] = (float(v) for v in trust[i] * seen_paths[member][i] + (1 - trust[i]) * np.array([d["x"], d["y"]]))
    _solve_paths(doc, evidence, bodies, projector, HIDDEN_PLACED_M, straight=False)


def stayed_put(known: np.ndarray, path: np.ndarray, fps: float) -> np.ndarray:
    trust = np.zeros(len(known))
    frames = np.flatnonzero(known)
    for a, b in zip(frames, frames[1:]):
        if 1 < b - a <= STAYED_SEC * fps and (np.abs(path[b] - path[a]) <= STAYED_M).all():
            trust[a:b + 1] = 1.0
    return trust


def drop_unlikely_slivers(doc: dict, evidence: SongEvidence, projector: Projector) -> None:
    fps = doc["video"]["fps"]
    for i, frame in enumerate(doc["frames"]):
        worn = [(torso_center(d), d["bbox"][3] - d["bbox"][1]) for d in frame["dancers"] if d["visible"] and not d["occluded"]]
        for member in evidence.members:
            hit = evidence.bibs.get((i, member))
            if hit and any(np.linalg.norm(bib_torso(hit, 1.0)[0] - centre) < OWN_BIB * height for centre, height in worn):
                del evidence.bibs[(i, member)]
    for member, track in member_tracks(doc).items():
        known = np.array([d["visible"] and not d["occluded"] for d in track])
        if not known.any():
            continue
        depth = np.interp(np.arange(len(track)), np.flatnonzero(known), [d["y"] for d, k in zip(track, known) if k])
        scale = pixels_per_metre(projector, projector.image(np.c_[np.zeros(len(track)), depth]))
        across = np.array([torso_center(d)[0] if k else 0.0 for d, k in zip(track, known)])
        slivers = {i: float(bib_torso(hit, 1.0)[0][0]) for (i, name), hit in evidence.bibs.items() if name == member}
        keep = believable_slivers(known, across, slivers, scale, fps)
        for i in slivers.keys() - keep:
            del evidence.bibs[(i, member)]


def torso_centre(dancer: dict) -> np.ndarray:
    return np.asarray(dancer["pose_3d"], float)[TORSO_JOINTS].mean(0)


@dataclass
class LowerBody:
    ankles: np.ndarray
    hips: np.ndarray
    pixels: np.ndarray
    seen: np.ndarray


def lower_bodies(doc: dict, evidence: SongEvidence) -> dict[str, LowerBody]:
    bodies = {}
    for member, track in member_tracks(doc).items():
        n = len(track)
        body = LowerBody(np.full((n, 2, 2), np.nan), np.full((n, 2), np.nan), np.ones(n), np.zeros(n, bool))
        for i, d in enumerate(track):
            if not d["visible"] or d["occluded"]:
                continue
            body.seen[i] = True
            ankles, hips, body.pixels[i] = lower_body(d, evidence.mesh_for(i, d))
            if ankles is not None:
                body.ankles[i] = ankles
            if hips is not None:
                body.hips[i] = hips
        bodies[member] = body
    return bodies


def measure_jumps(doc: dict, bodies: dict[str, LowerBody], projector: Projector) -> None:
    fps = doc["video"]["fps"]
    tracks = member_tracks(doc)
    heights, seen = [], []
    for member, track in tracks.items():
        body = bodies[member]
        known = ~np.isnan(body.ankles).any((1, 2)) & ~np.isnan(body.hips).any(1)
        low, hip = np.zeros(len(track)), np.zeros(len(track))
        low[known], hip[known] = body.ankles[known, :, 1].max(1), body.hips[known, 1]
        scale = floor_scale(projector, low, known, fps)
        lift = jump_lift(low, hip, scale, known, fps)
        for d, metres, pixels in zip(track, lift, lift * scale):
            d["lift"], d["lift_px"] = float(metres), float(pixels)
        heights.append(airborne_height(lift, fps))
        seen.append(body.seen)
    heights, seen = np.array(heights), np.array(seen)
    group = shared_jump(heights, seen)
    for track, own, mask in zip(tracks.values(), heights, seen):
        for d, z in zip(track, np.where(mask, own, group)):
            d["z"], d["is_airborne"] = round(float(z), 3), bool(z > 0)


def _solve_paths(doc: dict, evidence: SongEvidence, bodies: dict[str, LowerBody], projector: Projector, hidden_noise: float, straight: bool) -> None:
    fps = doc["video"]["fps"]
    half, depth = doc["stage"]["width_m"] / 2, doc["stage"]["depth_m"]
    for member, track in member_tracks(doc).items():
        active = np.array([i for i, d in enumerate(track) if d["visible"]])
        body = bodies[member]
        if len(active) < 4 or not body.seen[active].any():
            continue
        rows = [track[i] for i in active]
        visible = body.seen[active]
        prior = np.array([[d["x"], d["y"]] for d in rows])
        observed, ground, noise, seen = prior.copy(), projector.image(prior), np.ones((len(rows), 2)), visible.copy()

        ankles = np.where(np.isnan(body.ankles[active]), np.array([[d["foot_uv"]] * 2 for d in rows], float), body.ankles[active])[visible]
        pose = np.array([rows[k]["pose_3d"] for k in np.flatnonzero(visible)], float)
        lift = np.array([rows[k]["lift"] for k in np.flatnonzero(visible)])
        lower = ankles[np.arange(len(ankles)), ankles[:, :, 1].argmax(1)]
        ground[visible] = lower + np.c_[np.zeros(len(lift)), [rows[k]["lift_px"] for k in np.flatnonzero(visible)]]
        scale = pixels_per_metre(projector, ground[visible])
        hip_u = body.hips[active][visible, 0]
        hip_u = np.where(np.isnan(hip_u), ankles[:, :, 0].mean(1) - scale * pose[:, ANKLES, 0].mean(1), hip_u)
        observed[visible] = hip_ground(projector, ankles, hip_u, lift, pose, scale)
        noise[visible] = body.pixels[active][visible, None] * [0.5, 1.0]

        scale = pixels_per_metre(projector, ground)
        for k in np.flatnonzero(~visible):
            hit = evidence.bibs.get((int(active[k]), member))
            if hit:
                torso, noise[k] = bib_torso(hit, scale[k])
                across, rise, _ = torso_centre(rows[k])
                ground[k] = torso + scale[k] * np.array([-across, rise + rows[k]["z"]])
                seen[k] = True
        found = seen & ~visible
        if found.any():
            observed[found] = projector.stage(ground[found])
        if straight:
            steps, known = np.arange(len(rows)), np.flatnonzero(seen)
            prior[~seen] = np.stack([np.interp(steps, known, observed[known, axis]) for axis in (0, 1)], axis=1)[~seen]
        sigma = stage_noise(projector.to_stage, ground, noise)
        sigma = np.hypot(sigma, np.where(visible[:, None], [HIP_NOISE_M, POSE_DEPTH_NOISE_M], 0.0))
        path = solve_stage_path(observed, sigma, seen, visible, prior, fps, hidden_noise)
        path[:, 0] = np.clip(path[:, 0], -half, half)
        path[:, 1] = np.clip(path[:, 1], 0, depth)
        for d, (x, y) in zip(rows, path):
            d["x"], d["y"], d["anchor"] = round(float(x), 4), round(float(y), 4), "hips"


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
        scale = pixels_per_metre(projector, ground)
        root = ground - np.c_[np.zeros(len(rows)), scale * (pose[:, 0, 1] + [d["z"] for d in rows])]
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
