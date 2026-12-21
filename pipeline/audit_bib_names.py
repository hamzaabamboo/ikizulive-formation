import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

NAME_CHARS = {
    "polka": "高橋ポルカ",
    "mai": "麻衣",
    "akira": "五桐玲",
    "hanabi": "駒形火",
    "miracle": "金澤奇跡",
    "noriko": "調のこ",
    "yukuri": "春宮ゆく",
    "aurora": "此輝夜",
    "midori": "山田真緑",
    "shion": "佐々木翔音",
}
RUN_GAP = 30


def read_name(texts: list[dict]) -> str | None:
    seen = Counter()
    for text in texts:
        for ch in set(text["t"]):
            seen[ch] = max(seen[ch], text["c"])
    hits = {}
    for member, chars in NAME_CHARS.items():
        scores = [seen[c] for c in set(chars) if c in seen]
        if len(scores) >= 2 or (len(scores) == 1 and scores[0] >= 1):
            hits[member] = scores
    return next(iter(hits)) if len(hits) == 1 else None


def iou(a: list[float], b: list[float]) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def audit_song(paths: list[Path]) -> tuple[Counter, list[dict], list[dict]]:
    stats = Counter()
    flags = []
    reads = []
    rows = [json.loads(line) for path in paths for line in path.open()]
    for row in rows:
        labelled = [b for b in row["o"] if not b["m"].startswith("?")]
        for box in row["o"]:
            unlabelled = box["m"].startswith("?")
            stats["unlabelled_boxes" if unlabelled else "boxes"] += 1
            name = read_name(box["x"])
            if name is None:
                continue
            reads.append({"f": row["f"], "label": box["m"], "read": name, "r": box["r"]})
            if unlabelled:
                stats["unlabelled_read"] += 1
                continue
            stats["read"] += 1
            if name == box["m"]:
                stats["agree"] += 1
                continue
            owner = next((o for o in labelled if o["m"] == name), None)
            if owner is not None and iou(owner["r"], box["r"]) > 0.15:
                stats["neighbour"] += 1
                continue
            stats["disagree"] += 1
            flags.append({"f": row["f"], "label": box["m"], "read": name, "r": box["r"],
                          "text": [t["t"] for t in box["x"]], "owner_visible": owner is not None})
    return stats, flags, reads


def group_runs(flags: list[dict]) -> list[dict]:
    by_pair = defaultdict(list)
    for flag in flags:
        by_pair[(flag["label"], flag["read"])].append(flag)
    runs = []
    for (label, name), items in by_pair.items():
        items.sort(key=lambda x: x["f"])
        current = [items[0]]
        for item in items[1:]:
            if item["f"] - current[-1]["f"] > RUN_GAP:
                runs.append(current)
                current = []
            current.append(item)
        runs.append(current)
    return sorted(({"label": r[0]["label"], "read": r[0]["read"], "start": r[0]["f"], "end": r[-1]["f"],
                    "n": len(r), "samples": r} for r in runs), key=lambda r: r["start"])


def main() -> None:
    root = Path(sys.argv[1])
    report = {}
    by_song = defaultdict(list)
    for path in sorted(root.glob("ocr-*.jsonl")):
        by_song[path.name.removeprefix("ocr-").split(".")[0]].append(path)
    for song, paths in by_song.items():
        stats, flags, reads = audit_song(paths)
        (root / f"reads-{song}.json").write_text(json.dumps(reads))
        report[song] = {"stats": dict(stats), "runs": group_runs(flags)}
        runs = report[song]["runs"]
        print(song, dict(stats), "runs", len(runs), "multi", sum(r["n"] > 1 for r in runs), flush=True)
    (root / "audit.json").write_text(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
