from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from multihmr2 import infer_video, init_hmr_session


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sess = init_hmr_session(str(args.checkpoint))
    for seq in sorted(p for p in args.data.iterdir() if p.is_dir()):
        video = args.out / f"{seq.name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(seq / "img1" / "%08d.jpg"), "-c:v", "libx264", "-crf", "16", str(video)], check=True)
        frames_dir = args.out / f"_frames_{seq.name}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        preds = infer_video(sess, str(video), tmp_dir=str(frames_dir))
        lines, kpts = [], {}
        for frame, pred in enumerate(preds, start=1):
            if len(pred) == 0 or pred.persons.track_id is None:
                continue
            persons = pred.persons
            for tid, conf, j2d in zip(persons.track_id.tolist(), persons.conf.flatten().tolist(), persons.j2d.float().cpu().tolist()):
                xs, ys = [p[0] for p in j2d], [p[1] for p in j2d]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                lines.append(f"{frame},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1")
                kpts.setdefault(frame, []).append({"id": int(tid), "kp": [[round(x, 1), round(y, 1), 1.0] for x, y in j2d]})
        (args.out / f"{seq.name}.txt").write_text("\n".join(lines) + "\n")
        (args.out / f"{seq.name}.kpts.json").write_text(json.dumps(kpts))
        print(f"{seq.name} {time.time() - started:.1f}s frames={len(preds)}", flush=True)


if __name__ == "__main__":
    main()
