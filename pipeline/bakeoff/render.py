from __future__ import annotations

import argparse
import colorsys
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MODELS = ("baseline", "comotion", "4dhumans", "mhmr2")
LABELS = {
    "baseline": "Current: YOLO11x-pose + BoT-SORT",
    "comotion": "CoMotion (Apple, ICLR 2025)",
    "4dhumans": "4D-Humans / PHALP",
    "mhmr2": "Multi-HMR 2 (NAVER, ECCV 2026)",
}
SKELETON = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
CELL_W, CELL_H = 960, 540
MHMR2_INPUT_SIZE = 768
ANNY_TO_COCO = (
    "head", "eye.L", "eye.R", "temporalis01.L", "temporalis01.R",
    "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
    "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R",
)
DANCERS = 10


def colour(tid: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((tid * 0.618034) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def load_tracks(path: Path) -> dict[int, list[tuple[int, list[float]]]]:
    frames: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    if not path.exists():
        return frames
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        f, tid, x, y, w, h = line.split(",")[:6]
        frames[int(float(f))].append((int(float(tid)), [float(x), float(y), float(w), float(h)]))
    return frames


def load_kpts(path: Path, anny_labels: list[str] | None = None, scale: float = 1.0) -> dict[int, dict[int, list]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    index = [anny_labels.index(name) for name in ANNY_TO_COCO] if anny_labels else None

    def convert(kp: list) -> list:
        picked = [kp[i] for i in index] if index else kp
        return [[x * scale, y * scale, c] for x, y, c in picked]

    return {int(f): {p["id"]: convert(p["kp"]) for p in people} for f, people in raw.items()}


def scale_tracks(frames: dict[int, list], scale: float) -> dict[int, list]:
    return {f: [(tid, [v * scale for v in box]) for tid, box in people] for f, people in frames.items()}


def metrics(frames: dict[int, list], total: int) -> dict:
    counts = np.array([len(frames.get(f, [])) for f in range(1, total + 1)])
    first_seen: dict[int, int] = {}
    for f in sorted(frames):
        for tid, _ in frames[f]:
            first_seen.setdefault(tid, f)
    return {
        "unique_ids": len(first_seen),
        "ids_born_after_frame_1": sum(1 for f in first_seen.values() if f > 1),
        "mean_people_per_frame": round(float(counts.mean()), 2),
        "frames_with_all_10_pct": round(100.0 * float((counts >= DANCERS).mean()), 1),
    }


def draw(img: np.ndarray, people: list, kpts: dict[int, list]) -> None:
    for tid, (x, y, w, h) in people:
        c = colour(tid)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), c, 3)
        cv2.putText(img, str(tid), (int(x), max(30, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 7)
        cv2.putText(img, str(tid), (int(x), max(30, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, c, 3)
        kp = kpts.get(tid)
        if kp and len(kp) == 17:
            for a, b in SKELETON:
                if kp[a][2] > 0.3 and kp[b][2] > 0.3:
                    cv2.line(img, (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1])), c, 3)


def caption(cell: np.ndarray, title: str, stats: dict | None, frame_people: int) -> None:
    cv2.rectangle(cell, (0, 0), (CELL_W, 64), (20, 20, 20), -1)
    cv2.putText(cell, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    line = "no output" if stats is None else (
        f"IDs {stats['unique_ids']} | new mid-clip {stats['ids_born_after_frame_1']} | "
        f"tracked now {frame_people} | all-10 {stats['frames_with_all_10_pct']}%"
    )
    cv2.putText(cell, line, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def render(seq: str, clip: Path, results: Path, out_dir: Path) -> dict:
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    mhmr2_scale = width / MHMR2_INPUT_SIZE
    anny_labels = json.loads((results / "anny_bone_labels.json").read_text())
    tracks = {m: load_tracks(results / m / f"{seq}.txt") for m in MODELS}
    tracks["mhmr2"] = scale_tracks(tracks["mhmr2"], mhmr2_scale)
    kpts = {m: load_kpts(results / m / f"{seq}.kpts.json") for m in MODELS if m != "mhmr2"}
    kpts["mhmr2"] = load_kpts(results / "mhmr2" / f"{seq}.kpts.json", anny_labels, mhmr2_scale)
    present = {m: (results / m / f"{seq}.txt").exists() for m in MODELS}
    stats = {m: metrics(tracks[m], total) if present[m] else None for m in MODELS}
    raw = out_dir / f"{seq}_grid.raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30, (CELL_W * 2, CELL_H * 2))
    for f in range(1, total + 1):
        ok, img = cap.read()
        if not ok:
            break
        cells = []
        for m in MODELS:
            canvas = img.copy()
            people = tracks[m].get(f, [])
            draw(canvas, people, kpts[m].get(f, {}))
            cell = cv2.resize(canvas, (CELL_W, CELL_H))
            caption(cell, LABELS[m], stats[m], len(people))
            cells.append(cell)
        writer.write(np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]))
    writer.release()
    cap.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_dir / f"{seq}_grid.mp4")], check=True)
    raw.unlink()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for clip in sorted(args.clips.glob("*_*.mp4")):
        seq = clip.stem.split("_")[0]
        if seq == "hard":
            continue
        report[seq] = render(seq, clip, args.results, args.out)
        print(seq, json.dumps(report[seq]), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
