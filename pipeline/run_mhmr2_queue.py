from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO / "data" / "output"
COLAB = Path.home() / ".local" / "bin" / "colab"
LEDGER = Path.home() / ".claude-work" / "skills" / "colab-gpu" / "scripts" / "colab_ledger.py"
REMOTE = "/content/work"
RETRACK_PYTHON = "/content/bk/venv-baseline/bin/python"
SEEDED = ("{v}.mp4", "{v}.wav", "video_meta.json", "music_analysis.json")
POLL_SECONDS = 60
MIN_FREE_BYTES = 400 * 1024 * 1024
ENV = {**os.environ, "DO_NOT_TRACK": "1"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def colab(*args: str, stdin: str | None = None, timeout: int = 120) -> str:
    result = subprocess.run([str(COLAB), "--auth", "adc", *args], input=stdin, capture_output=True, text=True, env=ENV, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"colab {args[0]} failed: {result.stderr[-500:] or result.stdout[-500:]}")
    return result.stdout


def remote_status(session: str, video: str, first: bool) -> str:
    source = "track_full.log" if first else "queue.log"
    pattern = "TRACK_DONE\\|TRACK_FAIL" if first else f"TRACK_DONE {video}\\|TRACK_FAIL {video}"
    code = f'import subprocess;print(subprocess.run("grep -o \\"{pattern}\\" {REMOTE}/{source} | tail -n 1",shell=True,capture_output=True,text=True).stdout)'
    out = colab("exec", "-s", session, "--timeout", "60", stdin=code)
    return "done" if "TRACK_DONE" in out else "fail" if "TRACK_FAIL" in out else "running"


def wait_for_track(session: str, video: str, first: bool, max_hours: float) -> bool:
    deadline = time.time() + max_hours * 3600
    while time.time() < deadline:
        try:
            state = remote_status(session, video, first)
        except (RuntimeError, subprocess.TimeoutExpired) as err:
            log(f"{video}: status probe failed, retrying ({err})")
            state = "running"
        if state != "running":
            return state == "done"
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{video}: tracking did not finish within {max_hours} h")


def seed_video_dir(video: str, root: Path) -> Path:
    src, dst = SOURCE_ROOT / video, root / video
    dst.mkdir(parents=True, exist_ok=True)
    for pattern in SEEDED:
        name = pattern.format(v=video)
        if not (dst / name).exists():
            os.link(src / name, dst / name)
    source_state = json.loads((src / "state.json").read_text())
    state_path = dst / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for stage in ("download", "music"):
        state.setdefault(stage, source_state[stage])
    state_path.write_text(json.dumps(state, indent=1))
    return dst


def relink_remote(session: str, video: str) -> None:
    command = (
        f"cd {REMOTE} && {RETRACK_PYTHON} retrack.py {video}.raw_tracks.json {video}.retracked.json"
        f" && gzip -kf {video}.retracked.json"
    )
    code = f'import subprocess;r=subprocess.run({command!r},shell=True,capture_output=True,text=True);print(r.stdout[-400:]);print("RC",r.returncode,r.stderr[-800:])'
    out = colab("exec", "-s", session, "--timeout", "900", stdin=code, timeout=960)
    if "RC 0" not in out:
        raise RuntimeError(f"{video}: re-link failed: {out[-800:]}")
    log(f"{video}: re-linked {out.strip().splitlines()[0]}")


def fetch_tracks(session: str, video: str, video_dir: Path) -> None:
    relink_remote(session, video)
    gz = video_dir / "raw_tracks.json.gz"
    colab("download", "-s", session, f"{REMOTE}/{video}.retracked.json.gz", str(gz), timeout=900)
    with gzip.open(gz, "rb") as src, (video_dir / "raw_tracks.json").open("wb") as dst:
        shutil.copyfileobj(src, dst)
    gz.unlink()
    raw = json.loads((video_dir / "raw_tracks.json").read_text())
    if raw["video"].get("tracker") != "multi-hmr2" or raw["video"].get("identity_links") != "botsort":
        raise RuntimeError(f"{video}: downloaded tracks are not re-linked Multi-HMR 2 output")
    state_path = video_dir / "state.json"
    state = json.loads(state_path.read_text())
    for stage in ("track", "homography", "identity", "pass_a", "lift", "pass_b", "stabilize", "verify"):
        state.pop(stage, None)
    state["track"] = {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "tracker": "mhmr2", "identity_links": "botsort", "session": session, "frames": len(raw["frames"])}
    state_path.write_text(json.dumps(state, indent=1))


def run_pipeline(video: str, root: Path, gpu: str, session: str) -> bool:
    with (root / video / "process.log").open("w") as out:
        result = subprocess.run(
            [sys.executable, "-m", "ikizulive_pipeline.cli", "process", video, "--root", str(root), "--gpu", gpu, "--colab-session", session],
            cwd=REPO / "pipeline", stdout=out, stderr=subprocess.STDOUT, env=ENV,
        )
    return result.returncode == 0


def export(video: str, root: Path, web_dir: Path) -> None:
    titles = {s["id"]: s["title"] for s in json.loads((REPO / "web" / "public" / "songs" / "index.json").read_text())}
    cmd = [sys.executable, str(REPO / "pipeline" / "export_web.py"), str(root / video / f"{video}.formation.json"), "--youtube-id", video, "--out-dir", str(web_dir)]
    if video in titles:
        cmd += ["--title", titles[video]]
    subprocess.run(cmd, check=True, cwd=REPO, env=ENV)


def stop_runtime(session: str) -> None:
    colab("stop", "-s", session)
    if session in colab("sessions"):
        raise RuntimeError(f"{session} still listed after stop")
    subprocess.run([sys.executable, str(LEDGER), "snapshot", f"{session}:stop"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect queued Multi-HMR 2 tracks from Colab and run the rest of the pipeline per video")
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--session", default="ikz-bakeoff")
    parser.add_argument("--root", type=Path, default=REPO / "data" / "output_mhmr2")
    parser.add_argument("--web-dir", type=Path, default=REPO / "web" / "public" / "songs_mhmr2")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--max-hours-per-video", type=float, default=2.5)
    parser.add_argument("--stop-runtime", action="store_true")
    args = parser.parse_args()
    results = {}
    for i, video in enumerate(args.videos):
        log(f"{video}: waiting for tracking")
        if not wait_for_track(args.session, video, i == 0, args.max_hours_per_video):
            results[video] = "track failed"
            log(f"{video}: TRACK_FAIL on Colab")
            continue
        free = shutil.disk_usage(args.root).free
        if free < MIN_FREE_BYTES:
            results[video] = f"skipped: only {free / 2**30:.2f} GiB free"
            log(f"{video}: {results[video]}")
            continue
        video_dir = seed_video_dir(video, args.root)
        fetch_tracks(args.session, video, video_dir)
        log(f"{video}: tracks downloaded, running pipeline")
        started = time.time()
        ok = run_pipeline(video, args.root, args.gpu, args.session)
        status = "pipeline ok" if ok else f"pipeline exit non-zero, see {video_dir / 'process.log'}"
        formation = video_dir / f"{video}.formation.json"
        if formation.exists() and formation.stat().st_mtime > started:
            export(video, args.root, args.web_dir)
            status += ", exported"
        results[video] = status
        log(f"{video}: {status}")
    if args.stop_runtime:
        stop_runtime(args.session)
        log(f"{args.session}: stopped")
    log(f"QUEUE_FINISHED {json.dumps(results)}")


if __name__ == "__main__":
    main()
