from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ikizulive_pipeline.occlusion_estimators import CONTEXT_FRAMES, POSE_ESTIMATORS, XY_ESTIMATORS
from ikizulive_pipeline.paths import OUTPUT_ROOT

MIN_HOLE_FRAMES = 9
WINDOW_PAD = 30
BUCKETS = ((9, 30, "0.3-1s"), (30, 60, "1-2s"), (60, 150, "2-5s"), (150, 10**6, ">5s"))


def load_doc(path: Path) -> dict:
    doc = json.loads(path.read_text())
    frames = doc["frames"]
    n, members = len(frames), [m["id"] for m in doc["roster"]]
    xy = np.full((len(members), n, 2), np.nan)
    uv = np.full((len(members), n, 2), np.nan)
    observed = np.zeros((len(members), n), dtype=bool)
    pose = np.full((len(members), n, 17, 3), np.nan)
    for f, fr in enumerate(frames):
        for d in fr["dancers"]:
            m = members.index(d["member_id"])
            xy[m, f] = (d["x"], d["y"])
            uv[m, f] = d["foot_uv"]
            observed[m, f] = bool(d["visible"]) and not d["occluded"]
            if d["pose_3d"] is not None and observed[m, f]:
                pose[m, f] = d["pose_3d"]
    times = np.array([fr["t"] for fr in frames])
    matrix = np.array(doc["stage"]["homography"]["matrix"], dtype=np.float64)
    return {"xy": xy, "uv": uv, "observed": observed, "pose": pose, "times": times, "matrix": matrix, "members": members}


def active_range(observed: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(observed.any(axis=0))
    return int(idx[0]), int(idx[-1])


def occlusion_runs(observed: np.ndarray, lo: int, hi: int) -> list[int]:
    runs: list[int] = []
    for row in observed:
        count = 0
        for seen in row[lo : hi + 1]:
            if seen:
                if count:
                    runs.append(count)
                count = 0
            else:
                count += 1
    return runs


def sample_holes(data: dict, count: int, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    observed = data["observed"]
    lo, hi = active_range(observed)
    lengths = [r for r in occlusion_runs(observed, lo, hi) if r >= MIN_HOLE_FRAMES]
    if not lengths:
        return []
    bad = np.add.accumulate(~observed, axis=1)
    holes: list[tuple[int, int, int]] = []
    attempts = 0
    while len(holes) < count and attempts < count * 400:
        attempts += 1
        length = int(rng.choice(lengths))
        m = int(rng.integers(observed.shape[0]))
        s = int(rng.integers(lo + WINDOW_PAD, hi - length - WINDOW_PAD))
        a, b = s - WINDOW_PAD, s + length + WINDOW_PAD
        if bad[m, b] - bad[m, a - 1] == 0:
            holes.append((m, s, s + length - 1))
    return holes


def hole_window(data: dict, m: int, s: int, e: int) -> tuple[int, int, np.ndarray]:
    a, b = s - WINDOW_PAD, e + WINDOW_PAD + 1
    hidden = np.zeros(b - a, dtype=bool)
    hidden[s - a : e - a + 1] = True
    return a, b, hidden


def neighbour_tracks(data: dict, m: int, a: int, b: int) -> np.ndarray:
    others = [k for k in range(len(data["members"])) if k != m]
    track = data["xy"][others, a:b].copy()
    track[~data["observed"][others, a:b]] = np.nan
    return track


def project_xy_to_uv(xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homog = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(matrix).T
    return homog[:, :2] / homog[:, 2:3]


def evaluate_position(data: dict, holes: list[tuple[int, int, int]], name: str) -> list[dict]:
    fn = XY_ESTIMATORS[name]
    rows = []
    for m, s, e in holes:
        a, b, hidden = hole_window(data, m, s, e)
        truth = data["xy"][m, a:b]
        est = fn(data["times"][a:b], truth.copy(), hidden, neighbour_tracks(data, m, a, b))
        err = np.hypot(*(est[hidden] - truth[hidden]).T)
        foot_err = np.hypot(*(project_xy_to_uv(est[hidden], data["matrix"]) - data["uv"][m, a:b][hidden]).T)
        everyone = data["xy"][:, a:b][:, hidden]
        dist = np.hypot(everyone[..., 0] - est[hidden][None, :, 0], everyone[..., 1] - est[hidden][None, :, 1])
        rows.append({
            "frames": e - s + 1,
            "err": err,
            "foot_px": foot_err,
            "identity_ok": bool((dist.argmin(axis=0) == m).all()),
        })
    return rows


def pose_library(data: dict, m: int) -> tuple[np.ndarray, np.ndarray]:
    pose = data["pose"][m]
    ok = ~np.isnan(pose).any(axis=(1, 2))
    return np.nan_to_num(pose), ok


def evaluate_pose(data: dict, holes: list[tuple[int, int, int]], name: str) -> tuple[list[dict], float]:
    fn = POSE_ESTIMATORS[name]
    rows = []
    for m, s, e in holes:
        a, b, hidden = hole_window(data, m, s, e)
        library, ok = pose_library(data, m)
        if not ok[a - CONTEXT_FRAMES : b + CONTEXT_FRAMES].all():
            continue
        truth = library[a:b]
        masked = truth.copy()
        library_ok = ok.copy()
        library_ok[s : e + 1] = False
        others = np.stack([data["pose"][k, a:b] for k in range(len(data["members"])) if k != m])
        est = fn(masked, hidden, library, library_ok, others)
        mpjpe = np.linalg.norm(est - truth[hidden], axis=-1).mean(axis=1) * 100.0
        first_jump = float(np.linalg.norm(est[0] - truth[WINDOW_PAD - 1], axis=-1).mean()) * 100.0
        last_jump = float(np.linalg.norm(est[-1] - truth[b - a - WINDOW_PAD], axis=-1).mean()) * 100.0
        rows.append({"frames": e - s + 1, "mpjpe_cm": mpjpe, "boundary_cm": max(first_jump, last_jump)})
    normal = np.linalg.norm(np.diff(data["pose"], axis=1), axis=-1).mean(axis=-1)
    return rows, float(np.nanmedian(normal)) * 100.0


def bucket_of(frames: int) -> str:
    return next(label for lo, hi, label in BUCKETS if lo <= frames < hi)


def summarize(rows: list[dict], key: str) -> dict:
    if not rows:
        return {"holes": 0}
    values = np.concatenate([r[key] for r in rows])
    out = {"holes": len(rows), "mean": round(float(values.mean()), 3), "p95": round(float(np.percentile(values, 95)), 3)}
    out["by_bucket_mean"] = {
        label: round(float(np.concatenate([r[key] for r in rows if bucket_of(r["frames"]) == label]).mean()), 3)
        for _, _, label in BUCKETS
        if any(bucket_of(r["frames"]) == label for r in rows)
    }
    return out


def run(video_id: str, holes: int, seed: int, root: Path) -> dict:
    data = load_doc(root / video_id / f"{video_id}.formation.json")
    sampled = sample_holes(data, holes, np.random.default_rng(seed))
    lo, hi = active_range(data["observed"])
    report: dict = {
        "video": video_id,
        "holes": len(sampled),
        "hole_frames_median": int(np.median([e - s + 1 for _, s, e in sampled])) if sampled else 0,
        "active_slots_observed_pct": round(float(data["observed"][:, lo : hi + 1].mean()) * 100.0, 2),
        "position": {},
        "foot_px": {},
        "identity_ok_pct": {},
        "pose": {},
    }
    for name in XY_ESTIMATORS:
        rows = evaluate_position(data, sampled, name)
        report["position"][name] = summarize(rows, "err")
        report["foot_px"][name] = summarize(rows, "foot_px")
        report["identity_ok_pct"][name] = round(100.0 * float(np.mean([r["identity_ok"] for r in rows])), 1)
    for name in POSE_ESTIMATORS:
        rows, normal_cm = evaluate_pose(data, sampled, name)
        entry = summarize(rows, "mpjpe_cm")
        if rows:
            entry["boundary_jump_cm_mean"] = round(float(np.mean([r["boundary_cm"] for r in rows])), 2)
        report["pose"][name] = entry
        report["normal_frame_motion_cm"] = round(normal_cm, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out occlusion estimator benchmark")
    parser.add_argument("video_ids", nargs="+")
    parser.add_argument("--holes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    for vid in args.video_ids:
        report = run(vid, args.holes, args.seed, args.root)
        (args.root / vid / "occlusion_benchmark.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
