from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_DIR = REPO_ROOT / "pipeline"
OUTPUT_ROOT = REPO_ROOT / "data" / "output"
ROSTER_PATH = REPO_ROOT / "shared" / "roster" / "ikizulive.json"
DEFAULT_HOMOGRAPHY_PATH = PIPELINE_DIR / "homography_default.json"
REFERENCE_PROTOTYPES_PATH = PIPELINE_DIR / "member_prototypes.json"
MANUAL_KEYFRAMES_DIR = PIPELINE_DIR / "manual_keyframes"
REFERENCE_VIDEO_ID = "PV9lbj7hH5k"
REFERENCE_KEYFRAMES_PATH = PIPELINE_DIR / "reference" / f"{REFERENCE_VIDEO_ID}.keyframes.json"
CHECKPOINT_PATH = PIPELINE_DIR / "checkpoints" / "FT_MB_lite_h36m_global_lite.bin"
ANNY_DIR = PIPELINE_DIR / "anny"
SECTIONS_DIR = PIPELINE_DIR / "sections"


@dataclass(frozen=True)
class VideoPaths:
    video_id: str
    root: Path = OUTPUT_ROOT

    @property
    def dir(self) -> Path:
        return self.root / self.video_id

    def file(self, name: str) -> Path:
        return self.dir / name

    @property
    def manual_keyframes(self) -> Path:
        return MANUAL_KEYFRAMES_DIR / f"{self.video_id}.json"

    @property
    def video(self) -> Path:
        return self.file(f"{self.video_id}.mp4")

    @property
    def audio(self) -> Path:
        return self.file(f"{self.video_id}.wav")

    @property
    def raw_tracks(self) -> Path:
        return self.file("raw_tracks.json")

    @property
    def features(self) -> Path:
        return self.file("torso_features.npz")

    @property
    def kpts(self) -> Path:
        return self.file("kpts_2d.npz")

    @property
    def pose3d(self) -> Path:
        return self.file("pose3d.npz")

    @property
    def music(self) -> Path:
        return self.file("music_analysis.json")

    @property
    def prototypes(self) -> Path:
        return self.file(f"member_prototypes.{self.video_id}.json")

    @property
    def homography(self) -> Path:
        return self.file("homography.json")

    @property
    def homography_report(self) -> Path:
        return self.file("homography_check.json")

    @property
    def scatter(self) -> Path:
        return self.file("floor_scatter_calibration.jpg")

    @property
    def formation_raw(self) -> Path:
        return self.file(f"{self.video_id}.formation.raw.json")

    @property
    def formation(self) -> Path:
        return self.file(f"{self.video_id}.formation.json")

    @property
    def stabilize_report(self) -> Path:
        return self.file(f"{self.video_id}.stabilize_report.json")

    @property
    def build_report(self) -> Path:
        return self.file("build_report.json")

    @property
    def verify_dir(self) -> Path:
        return self.file("verify")

    @property
    def verify_report(self) -> Path:
        return self.verify_dir / "report.json"

    @property
    def state(self) -> Path:
        return self.file("state.json")

    @property
    def meta(self) -> Path:
        return self.file("video_meta.json")
