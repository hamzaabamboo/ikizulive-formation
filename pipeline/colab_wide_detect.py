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
from torchvision.ops import box_iou, roi_align
from transformers import AutoModel
from ultralytics import YOLO

DETECTOR = "yolo26x-pose.pt"
EMBED_MODEL = "facebook/dinov2-small"
DETECT_CONF = 0.1
DETECT_IOU = 0.85
SAME_BOX_IOU = 0.8
EMBED_SIZE = 168
UPPER_BODY = 0.62
TRAIN_STRIDE = 6
HIST_BINS = (6, 14, 14)
FOLD_FRAMES = 300
FOLDS = 5
EPOCHS = 40
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def crops(image: torch.Tensor, boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    index = torch.zeros(len(boxes), 1, device=boxes.device)
    return roi_align(image[None], torch.cat([index, boxes], 1).to(image.dtype), size, sampling_ratio=2, aligned=True)


def torso_boxes(boxes: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    points = pose[:, [5, 6, 11, 12]]
    good = points[:, :, 2].amin(1) > 0.3
    low, high = points[:, :, :2].amin(1), points[:, :, :2].amax(1)
    width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    center = (low[:, 0] + high[:, 0]) / 2
    half = torch.maximum(high[:, 0] - low[:, 0], 0.3 * width) * 0.4
    fitted = torch.stack([center - half, low[:, 1] + 0.1 * (high[:, 1] - low[:, 1]), center + half, high[:, 1]], 1)
    plain = torch.stack([boxes[:, 0] + 0.28 * width, boxes[:, 1] + 0.18 * height,
                         boxes[:, 2] - 0.28 * width, boxes[:, 1] + 0.5 * height], 1)
    return torch.where(good[:, None], fitted, plain)


def color_histogram(image: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    patch = crops(image, boxes, (32, 24)).clamp(0, 1).float()
    channels = (patch.mean(1), (patch[:, 0] - patch[:, 1]) * 0.5 + 0.5, ((patch[:, 0] + patch[:, 1]) / 2 - patch[:, 2]) * 0.5 + 0.5)
    bins = [(v * n).long().clamp(0, n - 1) for v, n in zip(channels, HIST_BINS)]
    code = ((bins[0] * HIST_BINS[1] + bins[1]) * HIST_BINS[2] + bins[2]).flatten(1)
    hist = torch.zeros(len(boxes), int(np.prod(HIST_BINS)), device=boxes.device)
    hist.scatter_add_(1, code, torch.ones_like(code, dtype=hist.dtype))
    return (hist / hist.sum(1, keepdim=True)).sqrt()


def extract(video: Path, known: list, labels: dict, hidden: set, detector: YOLO, embedder: torch.nn.Module) -> dict:
    device = "cuda"
    mean = torch.tensor(MEAN, device=device)[:, None, None]
    std = torch.tensor(STD, device=device)[:, None, None]
    cap = cv2.VideoCapture(str(video))
    out = {k: [] for k in ("frame", "fresh", "label", "wide", "feature")}
    started, detected = time.time(), 0
    for i, rows in enumerate(known):
        if not cap.grab():
            raise RuntimeError(f"{video} ended at {i} of {len(known)}")
        train = [r for r in rows if (i, r[0], r[2]) in labels] if i % TRAIN_STRIDE == 0 else []
        if i not in hidden and not train:
            continue
        bgr = cap.retrieve()[1]
        boxes = torch.tensor([r[1] for r in train], dtype=torch.float32, device=device).reshape(-1, 4)
        pose = torch.tensor([r[4] for r in train], dtype=torch.float32, device=device).reshape(-1, 17, 3)
        conf = torch.ones(len(train), device=device)
        fresh = 0
        if i in hidden:
            result = detector.predict(bgr, imgsz=1920, conf=DETECT_CONF, iou=DETECT_IOU, classes=[0], verbose=False, half=True)[0]
            found = result.boxes.xyxy.float()
            old = torch.tensor([r[1] for r in rows], dtype=torch.float32, device=device).reshape(-1, 4)
            keep = torch.nonzero(box_iou(found, old).amax(1) < SAME_BOX_IOU).flatten() if len(found) and len(old) else torch.arange(len(found), device=device)
            fresh = len(keep)
            detected += 1
            boxes = torch.cat([boxes, found[keep]])
            pose = torch.cat([pose, result.keypoints.data[keep].float()])
            conf = torch.cat([conf, result.boxes.conf[keep].float()])
        if not len(boxes):
            continue
        rgb = torch.from_numpy(bgr).to(device).permute(2, 0, 1).flip(0).float() / 255
        with torch.no_grad():
            upper = boxes.clone()
            upper[:, 3] = boxes[:, 1] + UPPER_BODY * (boxes[:, 3] - boxes[:, 1])
            embed = embedder(crops((rgb - mean) / std, upper, (EMBED_SIZE, EMBED_SIZE)).half()).last_hidden_state[:, 0].float()
            feature = torch.cat([2 * F.normalize(embed, dim=1), 3 * color_histogram(rgb, torso_boxes(boxes, pose))], 1)
        out["frame"] += [i] * len(boxes)
        out["fresh"] += [False] * len(train) + [True] * fresh
        out["label"] += [labels[(i, r[0], r[2])] for r in train] + [-1] * fresh
        out["wide"].append(torch.cat([boxes, conf[:, None], pose.flatten(1)], 1).cpu())
        out["feature"].append(feature.half().cpu())
        if detected % 500 == 499 and fresh:
            print(f"{video.stem} {i + 1}/{len(known)} {(i + 1) / (time.time() - started):.1f} fps, {sum(out['fresh'])} new boxes", flush=True)
    return {k: torch.cat(v) if isinstance(v[0], torch.Tensor) else torch.tensor(v) for k, v in out.items()}


def classify(data: dict, members: int) -> tuple[torch.Tensor, float]:
    x, y = data["feature"].float().cuda(), data["label"].cuda()
    fold = (data["frame"] // FOLD_FRAMES % FOLDS).cuda()
    logits = torch.zeros(len(x), members, device="cuda")
    for k in range(FOLDS):
        train = torch.nonzero((fold != k) & (y >= 0)).flatten()
        model = torch.nn.Linear(x.shape[1], members).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
        for _ in range(EPOCHS):
            for part in train[torch.randperm(len(train), device="cuda")].split(2048):
                loss = F.cross_entropy(model(x[part]), y[part], label_smoothing=0.02)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            logits[fold == k] = model(x[fold == k])
    known = y >= 0
    return logits.log_softmax(1).cpu(), float((logits[known].argmax(1) == y[known]).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("songs", nargs="+")
    args = parser.parse_args()
    detector = YOLO(DETECTOR)
    embedder = AutoModel.from_pretrained(EMBED_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    for song in args.songs:
        payload = json.loads(gzip.decompress((args.work / f"{song}.boxes.json.gz").read_bytes()))
        labels = {(f, s, i): m for f, s, i, m in payload["labels"]}
        data = extract(args.work / f"{song}.mp4", payload["frames"], labels, set(payload["hidden"]), detector, embedder)
        logits, accuracy = classify(data, len(payload["members"]))
        fresh = data["fresh"].numpy()
        np.savez_compressed(args.work / f"{song}.wide.npz", members=payload["members"], frame=data["frame"].numpy()[fresh].astype(np.int32),
                            wide=data["wide"].numpy()[fresh].round(2).astype(np.float32), logits=logits.numpy()[fresh].astype(np.float16))
        print(f"DONE {song} frames {len(payload['hidden'])} new boxes {int(fresh.sum())} out-of-fold accuracy {accuracy:.4f}", flush=True)


if __name__ == "__main__":
    main()
