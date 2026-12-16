from __future__ import annotations

import gzip
import shutil

from .colab_runner import ColabSession
from .paths import ANNY_DIR, CHECKPOINT_PATH, PIPELINE_DIR, VideoPaths

REMOTE = "/content/work"
SOURCES = PIPELINE_DIR / "src" / "ikizulive_pipeline"
MHMR2_REPO = "https://github.com/naver/multi-hmr2"
MHMR2_VENV = "/content/venv-mhmr2"
MHMR2_MINUTES_PER_VIDEO = 120
YOLO_MINUTES_PER_VIDEO = 30


def _setup_yolo(session: ColabSession) -> str:
    session.install("ultralytics", "lap")
    session.upload(PIPELINE_DIR / "colab_track.py", f"{REMOTE}/colab_track.py")
    return "python colab_track.py --video {video} --output {output}"


def _setup_mhmr2(session: ColabSession) -> str:
    session.sh(
        f"pip install -q uv && git clone -q {MHMR2_REPO} {REMOTE}/multi-hmr2"
        f" && uv venv -q -p 3.10 {MHMR2_VENV}"
        f" && uv pip install -q -p {MHMR2_VENV} -e {REMOTE}/multi-hmr2 opencv-python-headless ultralytics lap pyyaml",
        timeout=1800,
    )
    for script in ("colab_mhmr2_track.py", "retrack.py"):
        session.upload(PIPELINE_DIR / script, f"{REMOTE}/{script}")
    for name in ("bone_labels.json", "body_vertices.json"):
        session.upload(ANNY_DIR / name, f"{REMOTE}/anny_{name}")
    return (
        f"{MHMR2_VENV}/bin/python {REMOTE}/colab_mhmr2_track.py --video {{video}} --output {{output}}"
        f" --checkpoint {REMOTE}/checkpoints/multihmr2.pt --bone-labels {REMOTE}/anny_bone_labels.json"
        f" --body-vertices {REMOTE}/anny_body_vertices.json"
        f" && {MHMR2_VENV}/bin/python {REMOTE}/retrack.py {{output}} {{output}}"
    )


TRACKERS = {"mhmr2": (_setup_mhmr2, MHMR2_MINUTES_PER_VIDEO), "yolo": (_setup_yolo, YOLO_MINUTES_PER_VIDEO)}


def _session(default_name: str, gpu: str, reuse: str | None) -> ColabSession:
    return ColabSession(reuse, gpu, reuse=True) if reuse else ColabSession(default_name, gpu)


def track_on_colab(targets: list[VideoPaths], gpu: str = "T4", tracker: str = "mhmr2", reuse: str | None = None) -> dict:
    setup, minutes = TRACKERS[tracker]
    with _session(f"ikizulive-track-{tracker}", gpu, reuse) as session:
        session.sh(f"mkdir -p {REMOTE}")
        command = setup(session)
        session.upload(PIPELINE_DIR / "track_features.py", f"{REMOTE}/track_features.py")
        for t in targets:
            session.upload(t.video, f"{REMOTE}/{t.video_id}.mp4")
        script = " && ".join(
            command.format(video=f"{REMOTE}/{t.video_id}.mp4", output=f"{REMOTE}/{t.video_id}.raw_tracks.json")
            + f" && gzip -f {REMOTE}/{t.video_id}.raw_tracks.json"
            for t in targets
        )
        session.run_detached(script, REMOTE, "track", max_minutes=minutes * len(targets))
        for t in targets:
            gz = t.dir / "raw_tracks.json.gz"
            session.download(f"{REMOTE}/{t.video_id}.raw_tracks.json.gz", gz)
            with gzip.open(gz, "rb") as src, t.raw_tracks.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            gz.unlink()
    return {**session.report, "tracker": tracker}


def lift_on_colab(targets: list[VideoPaths], gpu: str = "T4", reuse: str | None = None) -> dict:
    with _session("ikizulive-lift", gpu, reuse) as session:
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
