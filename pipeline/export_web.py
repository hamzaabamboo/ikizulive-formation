import argparse
import base64
import json
import re
from pathlib import Path

FORMAT_VERSION = 2
ANCHORS = ["ankles", "knees", "hips", "shoulders", "head", "arm", "bbox"]
FLAG_OCCLUDED = 1
FLAG_HIDDEN = 2
FLAG_PARTIAL = 4
FLAG_STABLE = 8
FLAG_POSE = 16
FLAG_AIRBORNE = 32
ANCHOR_SHIFT = 6
POS_SCALE = 1000
HEADING_SCALE = 1000
PIXEL_SCALE = 10
CONF_SCALE = 100
POSE_SCALE = 1000
COORD_MIN_CONF = 0.05


def zigzag(value: int) -> int:
    return (value << 1) ^ (value >> 63)


def put_varint(out: bytearray, value: int) -> None:
    u = zigzag(value)
    while u >= 0x80:
        out.append((u & 0x7F) | 0x80)
        u >>= 7
    out.append(u)


class TrackEncoder:
    def __init__(self) -> None:
        self.out = bytearray()
        self.state: dict[str, list[int]] = {}

    def delta(self, key: str, values: list[int]) -> None:
        prev = self.state.get(key)
        if prev is None:
            prev = [0] * len(values)
        for current, before in zip(values, prev):
            put_varint(self.out, current - before)
        self.state[key] = values

    def keypoints(self, keypoints: list[list[float]]) -> None:
        prev = self.state.get("kp") or [0] * 34
        coords: list[int] = []
        confs: list[int] = []
        for i, (kx, ky, kc) in enumerate(keypoints):
            conf = round(kc * CONF_SCALE)
            confs.append(conf)
            if kc > COORD_MIN_CONF:
                coords += [round(kx * PIXEL_SCALE), round(ky * PIXEL_SCALE)]
            else:
                coords += [prev[i * 2], prev[i * 2 + 1]]
        self.delta("kp", coords)
        self.delta("kc", confs)

    def dancer(self, d: dict) -> None:
        hidden = d.get("visible") is False
        pose = d.get("pose_3d")
        has_pose = (not hidden) and bool(pose) and len(pose) == 17
        flags = 0
        if d.get("occluded"):
            flags |= FLAG_OCCLUDED
        if hidden:
            flags |= FLAG_HIDDEN
        if d.get("partial"):
            flags |= FLAG_PARTIAL
        if d.get("pose_stable") is True:
            flags |= FLAG_STABLE
        if has_pose:
            flags |= FLAG_POSE
        if d.get("is_airborne"):
            flags |= FLAG_AIRBORNE
        anchor = d.get("anchor")
        anchor_code = ANCHORS.index(anchor) + 1 if anchor in ANCHORS else 0
        flags |= anchor_code << ANCHOR_SHIFT
        put_varint(self.out, flags)
        self.delta(
            "pos",
            [
                round(d["x"] * POS_SCALE),
                round(d["y"] * POS_SCALE),
                round((d.get("z") or 0) * POS_SCALE),
            ],
        )
        if hidden:
            return
        self.delta("hd", [round(d["heading"] * HEADING_SCALE)])
        self.delta("bb", [round(v * PIXEL_SCALE) for v in d["bbox"]])
        self.delta("ft", [round(v * PIXEL_SCALE) for v in d["foot_uv"]])
        self.keypoints(d["keypoints"])
        if has_pose:
            self.delta("p3", [round(c * POSE_SCALE) for p in pose for c in p])


def round_list(values: list[float], digits: int) -> list[float]:
    return [round(v, digits) for v in values]


def pick_title(doc: dict, video_id: str) -> str:
    return doc["video"].get("title") or video_id


def build_compact(doc: dict) -> dict:
    frames = doc["frames"]
    track_ids = sorted({d["track_id"] for f in frames for d in f["dancers"]})
    encoders = {tid: TrackEncoder() for tid in track_ids}
    presence = {tid: [] for tid in track_ids}
    for index, frame in enumerate(frames):
        by_track = {d["track_id"]: d for d in frame["dancers"]}
        for tid in track_ids:
            dancer = by_track.get(tid)
            presence[tid].append(0 if dancer is None else 1)
            if dancer is not None:
                encoders[tid].dancer(dancer)
    tracks = []
    for tid in track_ids:
        bits = presence[tid]
        absent = [i for i, p in enumerate(bits) if not p]
        track = {
            "id": tid,
            "member": next(
                (d.get("member_id") for f in frames for d in f["dancers"] if d["track_id"] == tid),
                None,
            ),
            "data": base64.b64encode(bytes(encoders[tid].out)).decode("ascii"),
        }
        if absent:
            track["absent"] = absent
        tracks.append(track)
    audio = doc["audio"]
    return {
        "format": FORMAT_VERSION,
        "video": {
            key: doc["video"].get(key)
            for key in (
                "title",
                "source_url",
                "filename",
                "fps",
                "width",
                "height",
                "duration_sec",
                "frame_count",
                "sample_stride",
            )
        },
        "stage": {
            "width_m": doc["stage"]["width_m"],
            "depth_m": doc["stage"]["depth_m"],
            "numbering_step_m": doc["stage"]["numbering_step_m"],
        },
        "audio": {
            "bpm": audio["bpm"],
            "downbeat_offset_sec": audio["downbeat_offset_sec"],
            "beats": round_list(audio.get("beats", []), 3),
            "downbeats": round_list(audio.get("downbeats", []), 3),
            "segments": [
                {"label": s["label"], "start": round(s["start"], 3), "end": round(s["end"], 3)}
                for s in audio.get("segments", [])
            ],
            "rms_30hz": round_list(audio.get("rms_30hz", []), 3),
            "bars_8count": [
                {
                    "index": b["index"],
                    "start_sec": round(b["start_sec"], 3),
                    "end_sec": round(b["end_sec"], 3),
                }
                for b in audio.get("bars_8count", [])
            ],
        },
        "roster": doc["roster"],
        "track_member_map": doc["track_member_map"],
        "frame_count": len(frames),
        "tracks": tracks,
    }


def export_song(
    source: Path,
    out_dir: Path,
    youtube_id: str,
    title: str | None,
    artist: str,
) -> dict:
    doc = json.loads(source.read_text())
    compact = build_compact(doc)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{youtube_id}.json"
    target.write_text(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))
    entry = {
        "id": youtube_id,
        "youtubeId": youtube_id,
        "title": title or pick_title(doc, youtube_id),
        "artist": artist,
        "durationSec": round(doc["video"]["duration_sec"], 1),
        "file": f"songs/{youtube_id}.json",
    }
    update_manifest(out_dir / "index.json", entry)
    return {
        "source_bytes": source.stat().st_size,
        "compact_bytes": target.stat().st_size,
        "target": str(target),
    }


def update_manifest(path: Path, entry: dict) -> None:
    items = json.loads(path.read_text()) if path.exists() else []
    items = [i for i in items if i["id"] != entry["id"]]
    items.append(entry)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--youtube-id", required=True)
    parser.add_argument("--title")
    parser.add_argument("--artist", default="いきづらい部！")
    parser.add_argument("--out-dir", type=Path, default=Path("web/public/songs"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", args.youtube_id):
        raise SystemExit("invalid youtube id")
    result = export_song(args.source, args.out_dir, args.youtube_id, args.title, args.artist)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
