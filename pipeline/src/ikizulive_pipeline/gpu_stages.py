from __future__ import annotations

import gzip
import shutil
from pathlib import Path

from .colab_runner import ColabSession
from .paths import CHECKPOINT_PATH, PIPELINE_DIR, VideoPaths

REMOTE = "/content/work"
SOURCES = PIPELINE_DIR / "src" / "ikizulive_pipeline"


def track_on_colab(targets: list[VideoPaths], gpu: str = "T4") -> dict:
    with ColabSession("ikizulive-track", gpu) as session:
        session.sh(f"mkdir -p {REMOTE}")
        session.install("ultralytics", "lap")
        session.upload(PIPELINE_DIR / "colab_track.py", f"{REMOTE}/colab_track.py")
        for t in targets:
            session.upload(t.video, f"{REMOTE}/{t.video_id}.mp4")
        script = " && ".join(
            f"python colab_track.py --video {REMOTE}/{t.video_id}.mp4 --output {REMOTE}/{t.video_id}.raw_tracks.json"
            f" && gzip -f {REMOTE}/{t.video_id}.raw_tracks.json"
            for t in targets
        )
        session.run_detached(script, REMOTE, "track", max_minutes=30 * len(targets))
        for t in targets:
            gz = t.dir / "raw_tracks.json.gz"
            session.download(f"{REMOTE}/{t.video_id}.raw_tracks.json.gz", gz)
            with gzip.open(gz, "rb") as src, t.raw_tracks.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            gz.unlink()
    return session.report


def lift_on_colab(targets: list[VideoPaths], gpu: str = "T4") -> dict:
    with ColabSession("ikizulive-lift", gpu) as session:
        session.sh(f"mkdir -p {REMOTE}")
        session.upload(PIPELINE_DIR / "colab_motionbert.py", f"{REMOTE}/colab_motionbert.py")
        session.upload(SOURCES / "pose_lift.py", f"{REMOTE}/pose_lift.py")
        session.upload(CHECKPOINT_PATH, f"{REMOTE}/checkpoint.bin")
        for t in targets:
            session.upload(t.kpts, f"{REMOTE}/{t.video_id}.kpts.npz")
        script = " && ".join(
            f"python colab_motionbert.py --input {REMOTE}/{t.video_id}.kpts.npz"
            f" --checkpoint {REMOTE}/checkpoint.bin --output {REMOTE}/{t.video_id}.pose3d.npz"
            for t in targets
        )
        session.run_detached(script, REMOTE, "lift", max_minutes=20 * len(targets))
        for t in targets:
            session.download(f"{REMOTE}/{t.video_id}.pose3d.npz", t.pose3d)
    return session.report
