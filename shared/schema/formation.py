from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Keypoint = tuple[float, float, float]
BBox = tuple[float, float, float, float]
Matrix3x3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

ConflictKind = Literal[
    "id_swap",
    "track_break",
    "low_confidence",
    "duplicate_member",
    "missing_member",
]
ConflictSeverity = Literal["low", "medium", "high"]


class VideoCamera(BaseModel):
    x: float
    distance: float
    height: float
    pitch: float
    yaw: float
    focal_px: float


class VideoMetadata(BaseModel):
    title: str
    source_url: str | None = None
    filename: str
    fps: float
    width: int
    height: int
    duration_sec: float
    frame_count: int
    sample_stride: int = 1
    trim: tuple[float, float] | None = None
    camera: VideoCamera | None = None


class HomographyCalibration(BaseModel):
    matrix: Matrix3x3
    image_points: tuple[Vec2, Vec2, Vec2, Vec2]
    stage_points: tuple[Vec2, Vec2, Vec2, Vec2]
    calibrated: bool = False


class StageConfig(BaseModel):
    width_m: float = 10.0
    depth_m: float = 6.0
    numbering_step_m: float = 1.0
    homography: HomographyCalibration


class BarMarker(BaseModel):
    index: int
    start_sec: float
    end_sec: float
    label: str | None = None


class FormationSegment(BaseModel):
    id: str
    start_sec: float
    end_sec: float
    bar_start: int
    bar_end: int
    kind: Literal["hold", "transition"]
    label: str | None = None


AnchorKind = Literal["ankles", "knees", "hips", "shoulders", "head", "arm", "bbox"]


class MusicSegment(BaseModel):
    label: str
    start: float
    end: float


class AudioGrid(BaseModel):
    bpm: float
    downbeat_offset_sec: float = 0.0
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] = Field(default_factory=list)
    beat_positions: list[int] = Field(default_factory=list)
    segments: list[MusicSegment] = Field(default_factory=list)
    rms_30hz: list[float] = Field(default_factory=list)
    bars_8count: list[BarMarker] = Field(default_factory=list)
    formations: list[FormationSegment] = Field(default_factory=list)


class Member(BaseModel):
    id: str
    number: int
    name: str
    short_name: str
    color: str


class DancerObservation(BaseModel):
    track_id: int
    member_id: str | None = None
    x: float
    y: float
    z: float = 0.0
    is_airborne: bool = False
    occluded: bool = False
    visible: bool = True
    partial: bool = False
    anchor: AnchorKind | None = None
    raw_x: float
    raw_y: float
    heading: float = 0.0
    bbox: BBox
    foot_uv: Vec2
    keypoints: list[Keypoint]
    pose_3d: list[Vec3] | None = None
    confidence: float


class FrameData(BaseModel):
    frame_idx: int
    t: float
    dancers: list[DancerObservation] = Field(default_factory=list)


class TrackConflict(BaseModel):
    id: str
    frame_idx: int
    t: float
    kind: ConflictKind
    track_ids: list[int] = Field(default_factory=list)
    member_ids: list[str] = Field(default_factory=list)
    severity: ConflictSeverity = "medium"
    message: str
    resolved: bool = False


class FormationDocument(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    video: VideoMetadata
    stage: StageConfig
    audio: AudioGrid
    roster: list[Member]
    track_member_map: dict[str, str] = Field(default_factory=dict)
    frames: list[FrameData] = Field(default_factory=list)
    conflicts: list[TrackConflict] = Field(default_factory=list)
