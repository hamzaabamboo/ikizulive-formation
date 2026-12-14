from __future__ import annotations

import argparse
import json
from pathlib import Path

import allin1_infer
from colab_motionbert import run_motionbert_lift


def run_music_analysis(audio_path: Path, output_json: Path) -> None:
    res = allin1_infer.analyze(str(audio_path), device="cuda", out_dir=str(output_json.parent / "allin1_raw"))
    payload = {
        "bpm": float(res.bpm),
        "beats": [float(x) for x in res.beats],
        "downbeats": [float(x) for x in res.downbeats],
        "beat_positions": [int(x) for x in getattr(res, "beat_positions", [])],
        "segments": [
            {
                "label": str(s.label),
                "start": float(s.start),
                "end": float(s.end),
            }
            for s in res.segments
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2))
    print(
        f"Wrote {output_json}: bpm={payload['bpm']} beats={len(payload['beats'])} "
        f"downbeats={len(payload['downbeats'])} segments={len(payload['segments'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=Path("/content/full.wav"))
    parser.add_argument("--music-out", type=Path, default=Path("/content/music_analysis.json"))
    parser.add_argument("--kpts", type=Path, default=Path("/content/kpts_2d_clean.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/content/FT_MB_lite_h36m_global_lite.bin"))
    parser.add_argument("--pose-out", type=Path, default=Path("/content/pose3d_clean.npz"))
    args = parser.parse_args()

    run_music_analysis(args.audio, args.music_out)
    run_motionbert_lift(args.kpts, args.checkpoint, args.pose_out)


if __name__ == "__main__":
    main()
