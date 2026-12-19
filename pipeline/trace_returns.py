import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from return_evidence import consensus


def trace(sample, direction, frames, colors, names):
    start = sample["frame"]
    box = sample["bbox"]
    votes = Counter()
    history = []
    for offset in range(61):
        i = start + direction * offset
        if not 0 <= i < len(frames):
            break
        candidates = [d for d in frames[i]["detections"] if (
            d["track_id"] == track if offset else d["bbox"] == box
        )]
        if len(candidates) != 1:
            break
        d = candidates[0]
        track = d["track_id"]
        x, y, r, b = d["bbox"]
        if offset and np.hypot(x + r - box[0] - box[2], y + b - box[1] - box[3]) > (b - y) * 0.5:
            break
        box = d["bbox"]
        dist = np.linalg.norm(colors - (d["bib_lab"] + [0.4 * d["pants_luma"]]), axis=1)
        a, second = dist.argsort()[:2]
        if dist[a] < 23 and dist[second] - dist[a] > 6:
            votes[names[a]] += 1
        history.append([i, box])
    return dict(history=history, votes=votes, winner=consensus(votes) if votes.total() >= 10 else None)


def main():
    root = Path("data/output")
    folder = root / "accuracy/current"
    rows = json.loads((folder / "evidence.json").read_bytes())
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["assessment"] != "supported":
            groups[row["song"]].append((i, row))
    results = {}
    for song, group in groups.items():
        base = root / song
        frames = json.loads((base / "raw_tracks.json").read_bytes())["frames"]
        prototypes = json.loads((base / f"member_prototypes.{song}.json").read_bytes())["prototypes"]
        colors = np.array([p["bib_lab"] + [0.4 * p["pants_luma"]] for p in prototypes])
        names = [p["member_id"] for p in prototypes]
        for i, row in group:
            pair = [trace(sample, direction, frames, colors, names)
                    for (_, sample), direction in zip(row["pair"], (-1, 1))]
            results[i] = dict(song=song, member=row["member"], pair=pair)
            for j, side in enumerate(pair):
                if side["winner"] and side["winner"] != row["member"]:
                    print(i, j, row["member"], side["winner"], len(side["history"]))
        del frames
    (folder / "traces.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
