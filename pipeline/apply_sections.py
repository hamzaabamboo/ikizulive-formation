from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SECTIONS_DIR = REPO / "pipeline" / "sections"
ROOTS = (REPO / "data" / "output", REPO / "data" / "output_mhmr2")
WEB_SONGS = REPO / "web" / "public" / "songs"
NAMES = {
    "intro": "Intro",
    "verse": "Verse",
    "prechorus": "Pre-chorus",
    "pre-chorus": "Pre-chorus",
    "chorus": "Chorus",
    "bridge": "Bridge",
    "inst": "Instrumental",
    "instrumental": "Instrumental",
    "outro": "Outro",
    "silence": "Silence",
}
NUMBERED = {"Verse", "Pre-chorus", "Chorus"}


MAX_SEAM_GAP = 1.5
SEAM_MARGIN = 5.0


def merge_split(first: list[dict], second: list[dict], offset: float, overlap_end: float) -> list[dict]:
    second = [{**seg, "start": seg["start"] + offset, "end": seg["end"] + offset} for seg in second]
    lo, hi = offset + SEAM_MARGIN, overlap_end - SEAM_MARGIN
    bounds_a = [seg["start"] for seg in first if lo <= seg["start"] <= hi]
    bounds_b = [seg["start"] for seg in second if lo <= seg["start"] <= hi]
    pairs = sorted((abs(a - b), a, b) for a in bounds_a for b in bounds_b)
    if not pairs or pairs[0][0] > MAX_SEAM_GAP:
        raise SystemExit(f"no shared section boundary in {lo:.1f}-{hi:.1f} s: {bounds_a} vs {bounds_b}")
    cut = (pairs[0][1] + pairs[0][2]) / 2.0
    head = [{**seg, "end": min(seg["end"], cut)} for seg in first if seg["start"] < cut]
    tail = [{**seg, "start": max(seg["start"], cut)} for seg in second if seg["end"] > cut]
    return head + tail


def merge_adjacent(raw: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for seg in raw:
        name = NAMES[str(seg["label"]).strip().lower()]
        if merged and merged[-1]["name"] == name:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append({"name": name, "start": seg["start"], "end": seg["end"]})
    return merged


def normalise(raw: list[dict]) -> list[dict]:
    raw = merge_adjacent(raw)
    names = [seg["name"] for seg in raw]
    totals = Counter(names)
    seen: Counter = Counter()
    out = []
    for seg, name in zip(raw, names):
        seen[name] += 1
        label = f"{name} {seen[name]}" if name in NUMBERED and totals[name] > 1 else name
        out.append({"label": label, "start": round(float(seg["start"]), 3), "end": round(float(seg["end"]), 3)})
    return out


def update_json(path: Path, update) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    update(data)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) if path.stat().st_size > 1_000_000 else json.dumps(data, ensure_ascii=False, indent=1))
    return True


def apply(video: str, segments: list[dict], export: bool) -> dict:
    done = {"music_analysis": [], "formation": [], "exported": False}
    for root in ROOTS:
        vdir = root / video
        if update_json(vdir / "music_analysis.json", lambda d: d.__setitem__("segments", segments)):
            done["music_analysis"].append(str(vdir))
        if update_json(vdir / f"{video}.formation.json", lambda d: d["audio"].__setitem__("segments", segments)):
            done["formation"].append(str(vdir))
    mhmr2_formation = REPO / "data" / "output_mhmr2" / video / f"{video}.formation.json"
    if export and (WEB_SONGS / f"{video}.json").exists() and mhmr2_formation.exists():
        titles = {s["id"]: s["title"] for s in json.loads((WEB_SONGS / "index.json").read_text())}
        cmd = [sys.executable, str(REPO / "pipeline" / "export_web.py"), str(mhmr2_formation), "--youtube-id", video, "--out-dir", str(WEB_SONGS)]
        if video in titles:
            cmd += ["--title", titles[video]]
        subprocess.run(cmd, check=True, cwd=REPO, capture_output=True)
        done["exported"] = True
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply SongFormer section labels to music analysis, formations and the web export")
    parser.add_argument("songformer_dir", type=Path, help="Directory of SongFormer <video>.json outputs")
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--split", nargs=3, metavar=("VIDEO", "OFFSET", "OVERLAP_END"),
                        help="merge <VIDEO>_a.json and <VIDEO>_b.json (second half starts at OFFSET s) into <VIDEO>.json")
    args = parser.parse_args()
    if args.split:
        video, offset, overlap_end = args.split
        first = json.loads((args.songformer_dir / f"{video}_a.json").read_text())
        second = json.loads((args.songformer_dir / f"{video}_b.json").read_text())
        merged = merge_split(first, second, float(offset), float(overlap_end))
        (args.songformer_dir / f"{video}.json").write_text(json.dumps(merged, indent=1))
        print("merged", video, [(m["label"], round(m["start"], 1), round(m["end"], 1)) for m in merged])
        for half in ("a", "b"):
            (args.songformer_dir / f"{video}_{half}.json").rename(args.songformer_dir / f"{video}_{half}.part")
    SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.songformer_dir.glob("*.json")):
        video = path.stem
        segments = normalise(json.loads(path.read_text()))
        (SECTIONS_DIR / f"{video}.json").write_text(json.dumps(segments, ensure_ascii=False, indent=1))
        result = apply(video, segments, not args.no_export)
        print(video, [s["label"] for s in segments], json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
