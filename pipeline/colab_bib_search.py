from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np

BINS = np.array([8, 32, 32])
SHRINK = 3
TRAIN_STRIDE = 12
MIN_RATIO = 1.2
MIN_AREA = 0.06
TORSO_M = (0.36, 0.5)
HEAD_M = 0.2
LIMBS = ((5, 7, 0.16), (7, 9, 0.15), (6, 8, 0.16), (8, 10, 0.15), (11, 13, 0.24), (13, 15, 0.2), (12, 14, 0.24), (14, 16, 0.2))
RIVAL_MARGIN = 0.4


def codes(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, None, fx=1 / SHRINK, fy=1 / SHRINK, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.int32)
    light = lab[..., 0] * BINS[0] // 256
    a = np.clip((lab[..., 1] - 64) * BINS[1] // 128, 0, BINS[1] - 1)
    b = np.clip((lab[..., 2] - 64) * BINS[2] // 128, 0, BINS[2] - 1)
    return (light * BINS[1] + a) * BINS[2] + b


def fill(shape: tuple[int, int], quad: list, grow: float) -> np.ndarray:
    points = np.array(quad, float) / SHRINK
    center = points.mean(0)
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(center + (points - center) * grow).astype(np.int32)), 1)
    return mask.astype(bool)


def body_mask(shape: tuple[int, int], points: list, scale: float) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    size = scale / SHRINK
    p = np.round(np.array(points, float) / SHRINK).astype(int)
    for a, b, width in LIMBS:
        cv2.line(mask, tuple(map(int, p[a])), tuple(map(int, p[b])), 1, max(2, round(width * size)))
    head = p[:5].mean(0).round().astype(int)
    cv2.circle(mask, (int(head[0]), int(head[1])), max(2, round(HEAD_M * size)), 1, -1)
    return mask.astype(bool)


def learn(video: Path, frames: list, members: int) -> np.ndarray:
    size = int(np.prod(BINS))
    bib = np.zeros((members, size))
    rest = np.zeros((members, size))
    cap = cv2.VideoCapture(str(video))
    for i, frame in enumerate(frames):
        if not cap.grab():
            raise RuntimeError(f"{video} ended at {i}")
        if i % TRAIN_STRIDE or not frame["seen"]:
            continue
        code = codes(cap.retrieve()[1])
        whole = np.bincount(code.ravel(), minlength=size)
        for member, quad, clear, *_ in frame["seen"]:
            around = np.bincount(code[fill(code.shape, quad, 1.3)], minlength=size)
            rest[member] += whole - around
            if clear:
                bib[member] += np.bincount(code[fill(code.shape, quad, 0.8)], minlength=size)
    bib = np.stack([[cv2.GaussianBlur(plane.astype(np.float32), (3, 3), 0) for plane in v.reshape(BINS)] for v in bib])
    bib = bib.reshape(members, size) + 0.5
    rest = rest + 50
    share = np.log(bib / bib.sum(1, keepdims=True))
    rivals = np.stack([np.delete(share, m, axis=0).max(0) for m in range(members)])
    return np.minimum(share - np.log(rest / rest.sum(1, keepdims=True)), share - rivals + MIN_RATIO - RIVAL_MARGIN)


def search(ratio: np.ndarray, blocked: np.ndarray, x: float, y: float, radius: float, scale: float) -> list | None:
    x, y, radius = x / SHRINK, y / SHRINK, radius / SHRINK
    h, w = ratio.shape
    x1, x2 = int(max(0, x - radius)), int(min(w, x + radius + 1))
    y1, y2 = int(max(0, y - 0.6 * radius)), int(min(h, y + 0.6 * radius + 1))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    window = np.where(blocked[y1:y2, x1:x2], -1.0, np.clip(ratio[y1:y2, x1:x2], -3, 5)).astype(np.float32)
    good = (cv2.blur(window, (3, 3)) > MIN_RATIO).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(good, connectivity=8)
    expected = TORSO_M[0] * TORSO_M[1] * (scale / SHRINK) ** 2
    best = None
    for k in range(1, count):
        area = stats[k, cv2.CC_STAT_AREA] / expected
        if area < MIN_AREA:
            continue
        cx, cy = centers[k] + (x1, y1)
        strength = float(window[labels == k].mean())
        score = min(area, 1.0) * strength * np.exp(-0.5 * ((cx - x) ** 2 + (cy - y) ** 2) / (0.6 * radius) ** 2)
        if best is None or score > best[0]:
            left, top, width, height = stats[k, :4]
            best = [float(score), cx, cy, left + x1, top + y1, left + x1 + width, top + y1 + height, area, strength]
    if best is None:
        return None
    return [round(best[0], 3), *(round(float(v) * SHRINK, 1) for v in best[1:7]), round(best[7], 3), round(best[8], 2)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("song")
    args = parser.parse_args()
    payload = json.loads(gzip.decompress((args.work / f"{args.song}.search.json.gz").read_bytes()))
    frames = payload["frames"]
    video = args.work / f"{args.song}.mp4"
    table = learn(video, frames, len(payload["members"]))
    print("learned", flush=True)
    cap = cv2.VideoCapture(str(video))
    found, checks = [], []
    started = time.time()
    for i, frame in enumerate(frames):
        if not cap.grab():
            raise RuntimeError(f"{video} ended at {i}")
        if not frame["hidden"] and not frame["check"]:
            continue
        code = codes(cap.retrieve()[1])
        blocked = {member: fill(code.shape, quad, 1.18) | body_mask(code.shape, points, scale)
                   for member, quad, _, points, scale in frame["seen"]}
        for kind, rows, sink in (("hidden", frame["hidden"], found), ("check", frame["check"], checks)):
            for member, x, y, radius, scale in rows:
                mask = np.zeros(code.shape, bool)
                for other, area in blocked.items():
                    if other != member:
                        mask |= area
                hit = search(table[member][code], mask, x, y, radius, scale)
                if hit or kind == "check":
                    sink.append([i, member, *(hit or [])])
        if i % 1000 == 999:
            print(f"{args.song} {i + 1}/{len(frames)} {(i + 1) / (time.time() - started):.1f} fps found {len(found)}", flush=True)
    (args.work / f"{args.song}.bibs.json").write_text(json.dumps({"members": payload["members"], "found": found, "checks": checks}))
    wanted = sum(len(f["hidden"]) for f in frames)
    print("DONE", args.song, "found", len(found), "of", wanted, "check hits", sum(len(c) > 2 for c in checks), "of", len(checks), flush=True)


if __name__ == "__main__":
    main()
