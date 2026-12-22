import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from src.ikizulive_pipeline.steady_grid import SAMPLE_RATE, build_grid, fit_phase, music_end, onset_envelope


def main() -> None:
    parser = argparse.ArgumentParser(description="Refit the beats of exported songs to one steady studio tempo and store the cut points")
    parser.add_argument("source", type=Path)
    parser.add_argument("songs", type=Path)
    parser.add_argument("--trim", type=Path)
    parser.add_argument("--meter", type=Path, default=Path(__file__).parent / "reference" / "meter.json")
    args = parser.parse_args()
    cuts = json.loads(args.trim.read_bytes()) if args.trim else {}
    meter = json.loads(args.meter.read_bytes())
    for entry in json.loads((args.songs / "index.json").read_bytes()):
        song = entry["id"]
        path = args.songs / f"{song}.json"
        doc = json.loads(path.read_bytes())
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(args.source / song / f"{song}.mp4"), "-ac", "1",
                              "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, np.float32)
        old = doc["audio"]
        detected = np.array(old["beats"])
        bpm = round(old["bpm"])
        end = music_end(audio)
        phase = fit_phase(onset_envelope(audio), detected, bpm, 15.0, end - 20)
        doc["audio"] = {**old, **build_grid(bpm, phase, np.array(old["downbeats"]), old["segments"], end,
                                             **meter.get(song, {}))}
        if song in cuts:
            doc["video"]["trim"] = cuts[song]
        path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        moved = np.abs(detected[:, None] - np.array(doc["audio"]["beats"])).min(1)
        print(song, bpm, "phase ms", round(1000 * phase), "beats", len(doc["audio"]["beats"]), "music ends", end, "trim", cuts.get(song),
              "old beats off by more than 50 ms", int((moved > 0.05).sum()), "of", len(detected), "| 4-count bars",
              sum(b["end_sec"] - b["start_sec"] < 6 * 60 / bpm for b in doc["audio"]["bars_8count"]), "of", len(doc["audio"]["bars_8count"]), flush=True)


if __name__ == "__main__":
    main()
