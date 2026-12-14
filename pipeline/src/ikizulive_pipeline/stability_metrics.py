from __future__ import annotations

import math

import numpy as np

from ikizulive_pipeline.pose_kinematics import (
    BONES,
    BONE_INDEX,
    ELBOWS,
    JOINTS,
    KNEES,
    keypoints_swapped,
    mirror_permutation,
    torso_frame,
    unit,
)

SLOTS = 10
TELEPORT_M = 0.5
SWAP_WINDOWS = (1, 2, 3)
YAW_JUMP = math.pi / 2
MIN_INTERIOR_DEG = 30.0
HYPEREXTENSION_DEG = 10.0
LR_SWAP_RATIO = 0.7


def _arrays(doc: dict) -> dict[str, np.ndarray]:
    frames = doc["frames"]
    n = len(frames)
    xy = np.full((n, SLOTS, 2), np.nan)
    uv = np.full((n, SLOTS, 2), np.nan)
    heading = np.full((n, SLOTS), np.nan)
    pose = np.full((n, SLOTS, JOINTS, 3), np.nan)
    kp = np.full((n, SLOTS, JOINTS, 3), np.nan)
    visible = np.zeros((n, SLOTS), bool)
    occluded = np.zeros((n, SLOTS), bool)
    mismatch = np.zeros((n, SLOTS), bool)
    track_map = doc.get("track_member_map", {})
    for i, frame in enumerate(frames):
        for d in frame["dancers"]:
            k = d["track_id"] - 1
            if not d.get("visible", True):
                continue
            visible[i, k] = True
            occluded[i, k] = bool(d.get("occluded"))
            xy[i, k] = (d["x"], d["y"])
            uv[i, k] = d["foot_uv"]
            heading[i, k] = d["heading"]
            mismatch[i, k] = d.get("member_id") != track_map.get(str(d["track_id"]), d.get("member_id"))
            if d.get("pose_3d") and len(d["pose_3d"]) == JOINTS:
                pose[i, k] = d["pose_3d"]
            if not d.get("occluded") and d.get("keypoints"):
                kp[i, k] = d["keypoints"]
    active = np.where(visible.any(1))[0]
    lo, hi = int(active[0]), int(active[-1]) + 1
    return {
        "xy": xy[lo:hi], "uv": uv[lo:hi], "heading": heading[lo:hi], "pose": pose[lo:hi],
        "kp": kp[lo:hi], "visible": visible[lo:hi], "occluded": occluded[lo:hi],
        "mismatch": mismatch[lo:hi],
    }


def _step(a: np.ndarray) -> np.ndarray:
    return np.hypot(*np.moveaxis(np.diff(a, axis=0), -1, 0))


def _swap_events(pos: np.ndarray, valid: np.ndarray, min_sep: float) -> int:
    found: set[tuple[int, int, int]] = set()
    for w in SWAP_WINDOWS:
        for i in range(SLOTS):
            for j in range(i + 1, SLOTS):
                ok = valid[w:, i] & valid[w:, j] & valid[:-w, i] & valid[:-w, j]
                keep = np.hypot(*(pos[w:, i] - pos[:-w, i]).T) + np.hypot(*(pos[w:, j] - pos[:-w, j]).T)
                swap = np.hypot(*(pos[w:, i] - pos[:-w, j]).T) + np.hypot(*(pos[w:, j] - pos[:-w, i]).T)
                sep = np.hypot(*(pos[:-w, i] - pos[:-w, j]).T)
                hit = ok & (swap < 0.5 * keep) & (sep > min_sep)
                for t in np.where(hit)[0]:
                    found.add((i, j, int(t)))
    return len(found)


def _interior(pose: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    u = pose[..., a, :] - pose[..., b, :]
    v = pose[..., c, :] - pose[..., b, :]
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def measure(doc: dict) -> dict[str, tuple[int, int]]:
    a = _arrays(doc)
    visible, pose = a["visible"], a["pose"]
    total = int(visible.sum())
    pairs = int((visible[1:] & visible[:-1]).sum())
    out: dict[str, tuple[int, int]] = {}
    step = _step(a["xy"])
    both = visible[1:] & visible[:-1]
    out["teleports >0.5 m/frame"] = (int(((step > TELEPORT_M) & both).sum()), pairs)
    observed = visible & ~a["occluded"]
    out["label swaps (stage position, observed)"] = (_swap_events(a["xy"], observed, 0.15), int((observed[1:] & observed[:-1]).sum()))
    out["occluded-fill crossings (info)"] = (_swap_events(a["xy"], visible, 0.15) - out["label swaps (stage position, observed)"][0], pairs)
    out["label swaps (image foot_uv)"] = (_swap_events(a["uv"], observed, 20.0), int((observed[1:] & observed[:-1]).sum()))
    out["color mismatches (member_id vs map)"] = (int(a["mismatch"].sum()), total)

    wrap = lambda d: (d + math.pi) % (2 * math.pi) - math.pi
    raw_diff = np.diff(a["heading"], axis=0)
    out["yaw jumps >90deg (raw, viewer lerp)"] = (int((np.abs(np.nan_to_num(raw_diff)) > YAW_JUMP)[both].sum()), pairs)
    out["yaw jumps >90deg (wrapped)"] = (int((np.abs(np.nan_to_num(wrap(raw_diff))) > YAW_JUMP)[both].sum()), pairs)

    has_pose = ~np.isnan(pose[:, :, 0, 0])
    out["frames without pose_3d"] = (int((visible & ~has_pose).sum()), total)
    pp = has_pose[1:] & has_pose[:-1]
    perm = mirror_permutation()
    keep = np.linalg.norm(pose[1:] - pose[:-1], axis=-1).sum(-1)
    swap = np.linalg.norm(pose[1:][:, :, perm] - pose[:-1], axis=-1).sum(-1)
    out["L/R swaps (3D joints)"] = (int(((swap < LR_SWAP_RATIO * keep) & pp).sum()), int(pp.sum()))
    kp = a["kp"]
    kp_swaps = 0
    kp_pairs = 0
    for member in range(SLOTS):
        for i in range(1, len(kp)):
            if np.isnan(kp[i, member, 0, 0]) or np.isnan(kp[i - 1, member, 0, 0]):
                continue
            kp_pairs += 1
            kp_swaps += int(keypoints_swapped(kp[i, member], kp[i - 1, member]))
    out["L/R swaps (2D keypoints)"] = (kp_swaps, kp_pairs)

    cvs = []
    for p, c in BONES:
        length = np.linalg.norm(pose[:, :, c] - pose[:, :, p], axis=-1)
        cvs.append(np.nanstd(length, 0) / np.nanmean(length, 0))
    cv = np.array(cvs)
    out["bone length CV >1% (member x bone)"] = (int((cv > 0.01).sum()), cv.size)
    out["_bone_cv_max"] = (int(round(float(np.nanmax(cv)) * 10000)), 10000)
    out["_bone_cv_mean"] = (int(round(float(np.nanmean(cv)) * 10000)), 10000)

    bad = 0
    for (upper, lower) in KNEES + ELBOWS:
        angle = _interior(pose, upper[0], upper[1], lower[1])
        bad += int(np.nansum(angle < MIN_INTERIOR_DEG))
    hyper = 0
    dirs = unit(np.nan_to_num(pose[:, :, [c for _, c in BONES]] - pose[:, :, [p for p, _ in BONES]]))
    lengths = np.nan_to_num(np.linalg.norm(pose[:, :, [c for _, c in BONES]] - pose[:, :, [p for p, _ in BONES]], axis=-1))
    for member in range(SLOTS):
        ok = has_pose[:, member]
        if not ok.any():
            continue
        d = dirs[ok, member]
        median = np.median(lengths[ok, member], axis=0)
        _, forward = torso_frame(d, median)
        for upper, lower in KNEES:
            t, s = d[:, BONE_INDEX[upper]], d[:, BONE_INDEX[lower]]
            plane = unit(forward - np.sum(forward * t, -1, keepdims=True) * t)
            hyper += int((np.degrees(np.arcsin(np.clip(np.sum(s * plane, -1), -1, 1))) > HYPEREXTENSION_DEG).sum())
    out["bad hinge angles (interior<30deg)"] = (bad, int(has_pose.sum()) * 4)
    out["knee hyperextension >10deg"] = (hyper, int(has_pose.sum()) * 2)
    return out
