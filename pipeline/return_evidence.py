import json
from collections import Counter
from pathlib import Path

from src.ikizulive_pipeline.label_remap import _iou


def consensus(votes):
    if not votes:
        return None
    name, count = votes.most_common(1)[0]
    return name if count >= max(3, 0.8 * votes.total()) else None


def tracker_vote(samples, frames):
    votes = Counter()
    for sample in samples:
        dancers = frames[sample["frame"]]["dancers"]
        ranked = sorted(
            (_iou(sample["bbox"], d["bbox"]), d["member_id"])
            for d in dancers if d["visible"] and not d["occluded"]
        )
        if not ranked or ranked[-1][0] < 0.5:
            continue
        if len(ranked) > 1 and ranked[-1][0] - ranked[-2][0] < 0.15:
            continue
        votes[ranked[-1][1]] += 1
    return consensus(votes)


def classify(member, color, tracker):
    votes = {color, tracker} - {None}
    if not votes:
        return "insufficient"
    if votes == {member}:
        return "supported"
    if color == tracker:
        return "contradicted"
    return "disputed"


def main():
    root = Path("data/output/accuracy")
    checks = json.loads((root / "current/votes.json").read_bytes())
    lookup = {(r["song"], r["member"], r["start"], r["end"]): r for r in checks}
    for line in (root / "gaps.jsonl").open():
        row = json.loads(line)
        if row["mode"] != "viewer":
            continue
        song = row["id"]
        frames = json.loads((Path("data/output_mhmr2") / song / f"{song}.formation.json").read_bytes())["frames"]
        for gap in row["gaps"]:
            if not gap["alternatives"]:
                continue
            r = lookup[song, gap["member"], gap["start"], gap["end"]]
            states = []
            for j, key in enumerate(("before", "after")):
                samples = [s for s in gap["samples"] if (s["frame"] > gap["end"]) == bool(j)]
                tracker = tracker_vote(samples, frames)
                color = r["pair"][j][0]
                state = classify(r["member"], color, tracker)
                r[key] = dict(tracker=tracker, color=color, state=state)
                states.append(state)
            r["assessment"] = next(k for k in ("contradicted", "disputed", "insufficient", "supported") if k in states)
        del frames
    (root / "current/evidence.json").write_text(json.dumps(checks, indent=2))
    print(Counter(r["assessment"] for r in checks))
    for i, r in enumerate(checks):
        if r["assessment"] == "contradicted":
            print(i, r["member"], r["before"], r["after"])


if __name__ == "__main__":
    main()
