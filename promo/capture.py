from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

SESSION = "ikz-promo"
ENV = {**os.environ, "AGENT_BROWSER_ARGS": "--use-mock-keychain,--password-store=basic"}
SEEK_JS = """(async () => {
  const v = document.querySelector('video');
  await new Promise((resolve) => { v.addEventListener('seeked', resolve, { once: true }); v.currentTime = %f; });
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  return v.currentTime;
})()"""


def browser(*args: str) -> str:
    result = subprocess.run(["agent-browser", "--session", SESSION, *args], capture_output=True, text=True, env=ENV, timeout=60)
    if result.returncode:
        raise RuntimeError(f"agent-browser {args[0]} failed: {result.stderr or result.stdout}")
    return result.stdout


def apply_actions(actions: list[list[str]]) -> None:
    for action in actions:
        browser(*action)
        time.sleep(0.4)


def capture_segment(seg: dict, fps: int, out_dir: Path, shot: Path) -> Path:
    apply_actions(seg.get("actions", []))
    out = out_dir / f"{seg['id']}.mp4"
    crop = seg.get("crop")
    vf = f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]},scale=1920:1080:flags=lanczos" if crop else "scale=1920:1080:flags=lanczos"
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
         "-vf", f"{vf},format=yuv420p", "-c:v", "libx264", "-crf", "14", "-preset", "medium", str(out)],
        stdin=subprocess.PIPE,
    )
    frames = seg["end_frame"] - seg["start_frame"]
    for i in range(frames):
        t = seg["song_t0"] + (seg["start_frame"] + i) / fps
        browser("eval", SEEK_JS % t)
        browser("screenshot", str(shot))
        encoder.stdin.write(shot.read_bytes())
        if i % 30 == 0:
            print(f"{seg['id']}: {i}/{frames}", flush=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f"ffmpeg failed for {seg['id']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Record promo segments frame by frame from the running app")
    parser.add_argument("edit", type=Path, help="edit.json with fps, song_t0 and segments")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "segments")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    edit = json.loads(args.edit.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    shot = args.out / "frame.png"
    for seg in edit["segments"]:
        if args.only and seg["id"] not in args.only:
            continue
        seg = {**seg, "song_t0": edit["song_t0"]}
        print("segment", seg["id"], "->", capture_segment(seg, edit["fps"], args.out, shot), flush=True)


if __name__ == "__main__":
    main()
