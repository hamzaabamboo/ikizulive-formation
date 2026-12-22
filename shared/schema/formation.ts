export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Keypoint = [number, number, number];
export type BBox = [number, number, number, number];
export type Matrix3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
];

export interface VideoMetadata {
  title: string;
  source_url: string | null;
  filename: string;
  fps: number;
  width: number;
  height: number;
  duration_sec: number;
  frame_count: number;
  sample_stride: number;
  trim?: [number, number];
  camera?: VideoCamera;
}

export interface VideoCamera {
  x: number;
  distance: number;
  height: number;
  pitch: number;
  yaw: number;
  focal_px: number;
}

export interface HomographyCalibration {
  matrix: Matrix3x3;
  image_points: [Vec2, Vec2, Vec2, Vec2];
  stage_points: [Vec2, Vec2, Vec2, Vec2];
  calibrated: boolean;
}

export interface StageConfig {
  width_m: number;
  depth_m: number;
  numbering_step_m: number;
  homography: HomographyCalibration;
}

export interface BarMarker {
  index: number;
  start_sec: number;
  end_sec: number;
  label?: string;
}

export interface FormationSegment {
  id: string;
  start_sec: number;
  end_sec: number;
  bar_start: number;
  bar_end: number;
  kind: "hold" | "transition";
  label?: string;
}

export interface MusicSegment {
  label: string;
  start: number;
  end: number;
}

export interface AudioGrid {
  bpm: number;
  downbeat_offset_sec: number;
  beats: number[];
  downbeats?: number[];
  beat_positions?: number[];
  segments?: MusicSegment[];
  rms_30hz?: number[];
  bars_8count: BarMarker[];
  formations: FormationSegment[];
}

export interface Member {
  id: string;
  number: number;
  name: string;
  short_name: string;
  color: string;
}

export type AnchorKind =
  | "ankles"
  | "knees"
  | "hips"
  | "shoulders"
  | "head"
  | "arm"
  | "bbox";

export interface DancerObservation {
  track_id: number;
  member_id: string | null;
  x: number;
  y: number;
  z?: number;
  is_airborne?: boolean;
  occluded?: boolean;
  presence?: number;
  visible?: boolean;
  partial?: boolean;
  confirmed?: boolean;
  anchor?: AnchorKind;
  raw_x: number;
  raw_y: number;
  heading: number;
  bbox: BBox;
  foot_uv: Vec2;
  keypoints: Keypoint[];
  pose_3d?: Vec3[];
  pose_stable?: boolean;
  confidence: number;
}

export interface FrameData {
  frame_idx: number;
  t: number;
  dancers: DancerObservation[];
}

export type ConflictKind =
  | "id_swap"
  | "track_break"
  | "low_confidence"
  | "duplicate_member"
  | "missing_member";

export type ConflictSeverity = "low" | "medium" | "high";

export interface TrackConflict {
  id: string;
  frame_idx: number;
  t: number;
  kind: ConflictKind;
  track_ids: number[];
  member_ids: string[];
  severity: ConflictSeverity;
  message: string;
  resolved: boolean;
}

export interface FormationDocument {
  schema_version: "1.0.0";
  video: VideoMetadata;
  stage: StageConfig;
  audio: AudioGrid;
  roster: Member[];
  track_member_map: Record<string, string>;
  frames: FrameData[];
  conflicts: TrackConflict[];
}

export const COCO_KEYPOINT_NAMES = [
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
] as const;

export const COCO_SKELETON_EDGES: ReadonlyArray<[number, number]> = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
