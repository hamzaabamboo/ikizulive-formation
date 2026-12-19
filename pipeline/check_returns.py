import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.ikizulive_pipeline.label_remap import _iou


def assess(samples, raw, colors, names):
    votes = Counter()
    choices = []
    for sample in samples:
        detections = raw[sample["frame"]]["detections"]
        box = sample["bbox"]
        if not detections:
            continue
        d = max(detections, key=lambda p: _iou(box, p["bbox"]))
        if _iou(box, d["bbox"]) < 0.5:
            continue
        dist = np.linalg.norm(colors - (d["bib_lab"] + [0.4 * d["pants_luma"]]), axis=1)
        a, b = dist.argsort()[:2]
        gap = dist[b] - dist[a]
        if dist[a] < 23 and gap > 6:
            votes[names[a]] += 1
        choices.append((float(gap - dist[a]), sample))
    winner = next(iter(votes.most_common(1)), (None, 0))
    name = winner[0] if winner[1] >= max(3, 0.8 * votes.total()) else None
    return name, max(choices, key=lambda x: x[0])[1] if choices else samples[0]


def main():
    cv2.setNumThreads(1)
    root = Path("data/output/accuracy")
    checks = []
    images = []
    for line in (root / "gaps.jsonl").open():
        row = json.loads(line)
        if row["mode"] != "viewer":
            continue
        song = row["id"]
        base = root.parent / song
        raw = json.loads((base / "raw_tracks.json").read_bytes())["frames"]
        prototypes = json.loads((base / f"member_prototypes.{song}.json").read_bytes())["prototypes"]
        colors = np.array([p["bib_lab"] + [0.4 * p["pants_luma"]] for p in prototypes])
        names = [p["member_id"] for p in prototypes]
        requested = defaultdict(list)
        for g in row["gaps"]:
            if not g["alternatives"]:
                continue
            pair = []
            for after in (False, True):
                samples = [s for s in g["samples"] if (s["frame"] > g["end"]) == after]
                pair.append(assess(samples, raw, colors, names))
            member = g["member"]
            result = "conflict" if any(n and n != member for n, _ in pair) else "supported" if all(n for n, _ in pair) else "unclear"
            checks.append(dict(song=song, member=member, start=g["start"], end=g["end"], pair=pair,
                               alternatives=g["alternatives"], result=result))
            images.append(np.zeros((108, 116, 3), np.uint8))
            for j, (_, sample) in enumerate(pair):
                requested[sample["frame"]].append((images[-1], j, sample["bbox"]))
        cap = cv2.VideoCapture(str(base / f"{song}.mp4"))
        for i in range(max(requested, default=-1) + 1):
            if not cap.grab():
                raise ValueError((song, i))
            if i in requested:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError((song, i))
                for image, j, box in requested[i]:
                    x, y, r, b = map(int, box)
                    image[:88, j*58:j*58+56] = cv2.resize(frame[y:b, x:r], (56, 88))
        cap.release()
        print(song, len(checks), flush=True)
    root = root / "current"
    root.mkdir(exist_ok=True)
    (root / "votes.json").write_text(json.dumps(checks))
    for result in ("conflict", "unclear", "supported"):
        group = []
        for i, (check, image) in enumerate(zip(checks, images)):
            if check["result"] == result:
                cv2.putText(image, f'{i} {check["member"]}', (1, 102), 0, 0.42, (255, 255, 255), 1)
                group.append(image)
        print(result, len(group))
        for i in range(0, len(group), 80):
            page = group[i:i+80]
            page.extend([np.zeros_like(page[0])] * (-len(page) % 10))
            cv2.imwrite(str(root / f"{result}{i}.jpg"), np.vstack([np.hstack(page[j:j+10]) for j in range(0, len(page), 10)]))


if __name__ == "__main__":
    main()
