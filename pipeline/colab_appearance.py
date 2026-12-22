from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BIB_BINS = (6, 14, 14)
LEG_BINS = (6, 6, 6)
FOLD_FRAMES = 300
FOLDS = 5
EPOCHS = 15


def torso_and_legs(box: list[float], pose: list | None) -> tuple[list[float], list[float]]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if pose and all(pose[j][2] > 0.3 for j in (5, 6, 11, 12)):
        xs = [pose[j][0] for j in (5, 6, 11, 12)]
        top, low = (pose[5][1] + pose[6][1]) / 2, (pose[11][1] + pose[12][1]) / 2
        if low - top > 0.12 * h:
            half = max(max(xs) - min(xs), 0.3 * w) * 0.42
            center = sum(xs) / 4
            return [center - half, top + 0.08 * (low - top), center + half, low], [center - half, low, center + half, min(y2, low + (low - top))]
    return [x1 + 0.28 * w, y1 + 0.2 * h, x2 - 0.28 * w, y1 + 0.5 * h], [x1 + 0.28 * w, y1 + 0.55 * h, x2 - 0.28 * w, y1 + 0.85 * h]


def histogram(lab: np.ndarray, region: list[float], bins: tuple[int, int, int]) -> np.ndarray:
    height, width = lab.shape[:2]
    x1, x2 = (int(np.clip(v, 0, width)) for v in (region[0], region[2]))
    y1, y2 = (int(np.clip(v, 0, height)) for v in (region[1], region[3]))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return np.zeros(int(np.prod(bins)), np.float16)
    patch = lab[y1:y2, x1:x2].reshape(-1, 3)
    span = np.array([256, 128, 128], np.float32)
    low = np.array([0, 64, 64], np.float32)
    code = np.clip((patch - low) / span * bins, 0, np.array(bins) - 1).astype(np.int64)
    flat = (code[:, 0] * bins[1] + code[:, 1]) * bins[2] + code[:, 2]
    return np.sqrt(np.bincount(flat, minlength=int(np.prod(bins))) / len(flat)).astype(np.float16)


def extract(video: Path, frames: list) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    features = []
    started = time.time()
    for i, rows in enumerate(frames):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"{video} ended at {i} of {len(frames)}")
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        for row in rows:
            bib, legs = torso_and_legs(row[1], row[4])
            features.append(np.concatenate([histogram(lab, bib, BIB_BINS), histogram(lab, legs, LEG_BINS)]))
        if i % 1000 == 999:
            print(f"{video.stem} {i + 1}/{len(frames)} {(i + 1) / (time.time() - started):.1f} fps", flush=True)
    return np.stack(features)


def classify(features: np.ndarray, frame: np.ndarray, target: np.ndarray, members: int) -> tuple[np.ndarray, np.ndarray]:
    x = torch.from_numpy(features.astype(np.float32))
    y = torch.from_numpy(target)
    fold = torch.from_numpy(frame // FOLD_FRAMES % FOLDS)
    logits = torch.zeros(len(x), members)
    for k in range(FOLDS):
        train = torch.nonzero((fold != k) & (y >= 0)).flatten()
        model = torch.nn.Linear(x.shape[1], members)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=1e-3)
        for _ in range(EPOCHS):
            for part in train[torch.randperm(len(train))].split(4096):
                loss = F.cross_entropy(model(x[part]), y[part], label_smoothing=0.02)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            logits[fold == k] = model(x[fold == k])
    return logits.log_softmax(1).numpy(), logits.argmax(1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("song")
    args = parser.parse_args()
    payload = json.loads(gzip.decompress((args.work / f"{args.song}.boxes.json.gz").read_bytes()))
    members = payload["members"]
    lookup = {(f, s, i): m for f, s, i, m in payload["labels"]}
    keys = [(f, r[0], r[2]) for f, rows in enumerate(payload["frames"]) for r in rows]
    target = np.array([lookup.get(k, -1) for k in keys])
    frame = np.array([k[0] for k in keys])
    logits, best = classify(extract(args.work / f"{args.song}.mp4", payload["frames"]), frame, target, len(members))
    known = target >= 0
    recall = {m: round(float((best[target == j] == j).mean()), 3) for j, m in enumerate(members)}
    np.savez_compressed(
        args.work / f"{args.song}.appearance.npz", members=members, frame=frame.astype(np.int32),
        source=np.array([k[1] for k in keys], np.int8), index=np.array([k[2] for k in keys], np.int16),
        logits=logits.astype(np.float16),
    )
    print("DONE", args.song, "out-of-fold accuracy", round(float((best[known] == target[known]).mean()), 4), recall, flush=True)


if __name__ == "__main__":
    main()
