import type {
  DancerObservation,
  FormationDocument,
  FrameData,
  Keypoint,
  Vec2,
} from "@shared/schema/formation.ts";
import { IKIZULIVE_ROSTER } from "./formationLookup";

type StagePos = [number, number];

const FORMATIONS: StagePos[][] = [
  [
    [0.0, 1.3],
    [-1.4, 2.0],
    [1.4, 2.0],
    [-2.7, 2.9],
    [0.0, 2.8],
    [2.7, 2.9],
    [-3.8, 4.1],
    [-1.4, 4.2],
    [1.4, 4.2],
    [3.8, 4.1],
  ],
  [
    [-1.0, 1.5],
    [-3.1, 1.8],
    [1.0, 1.5],
    [3.1, 1.8],
    [0.0, 2.6],
    [-2.2, 3.6],
    [2.2, 3.6],
    [-4.0, 4.5],
    [0.0, 4.6],
    [4.0, 4.5],
  ],
  [
    [0.0, 1.2],
    [-1.8, 2.2],
    [1.8, 2.2],
    [-3.2, 3.4],
    [0.0, 3.2],
    [3.2, 3.4],
    [-1.9, 4.5],
    [1.9, 4.5],
    [-0.7, 5.0],
    [0.7, 5.0],
  ],
  [
    [0.0, 1.8],
    [-2.0, 1.6],
    [2.0, 1.6],
    [-3.5, 2.7],
    [3.5, 2.7],
    [-1.2, 3.4],
    [1.2, 3.4],
    [-2.8, 4.6],
    [0.0, 4.8],
    [2.8, 4.6],
  ],
];

function smoothstep(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function jumpHeightAt(t: number, mIdx: number): number {
  const pulse = (start: number, dur: number, peak: number) => {
    if (t < start || t > start + dur) return 0;
    const u = (t - start) / dur;
    return peak * 4 * u * (1 - u);
  };

  let z = 0;
  if (mIdx === 0) {
    z = Math.max(z, pulse(1.2, 0.72, 0.45));
  }
  if (mIdx === 1 || mIdx === 2) {
    z = Math.max(z, pulse(4.1, 0.68, 0.38));
  }
  if (mIdx % 2 === 0) {
    z = Math.max(z, pulse(7.8 + (mIdx % 3) * 0.14, 0.7, 0.42));
  }
  if (mIdx < 5) {
    z = Math.max(z, pulse(13.6, 0.74, 0.45));
  } else {
    z = Math.max(z, pulse(14.3, 0.7, 0.4));
  }
  z = Math.max(z, pulse(19.4 + mIdx * 0.06, 0.72, 0.44));
  return z;
}

function projectStageToImage(x: number, y: number, z: number, phase: number): {
  foot: Vec2;
  bbox: [number, number, number, number];
  keypoints: Keypoint[];
} {
  const depthScale = 1 - ((y - 1) / 5) * 0.32;
  const cx = 640 + x * (86 * depthScale);
  const jumpPx = z * 115 * depthScale;
  const footY = 635 - y * 44 - jumpPx;
  const h = 195 * depthScale;
  const w = 66 * depthScale;
  const bounce = Math.sin(phase) * 4 * depthScale;
  const sway = Math.cos(phase * 0.5) * 5 * depthScale;
  const jumpRatio = Math.min(1, z / 0.45);
  const tuckPx = jumpRatio * 14 * depthScale;

  const headX = cx + sway * 0.4;
  const headY = footY - h * 0.88 + bounce;
  const shoulderY = footY - h * 0.72 + bounce;
  const hipY = footY - h * 0.46 + bounce * 0.5 + tuckPx * 0.35;
  const kneeY = footY - h * 0.23 - tuckPx * 0.55;

  const armWave = Math.sin(phase) * 14 * depthScale;
  const armLift = jumpRatio * 34 * depthScale;
  const keypoints: Keypoint[] = [
    [headX, headY, 0.96],
    [headX - 4 * depthScale, headY - 2 * depthScale, 0.94],
    [headX + 4 * depthScale, headY - 2 * depthScale, 0.94],
    [headX - 7 * depthScale, headY, 0.9],
    [headX + 7 * depthScale, headY, 0.9],
    [cx - 17 * depthScale, shoulderY, 0.95],
    [cx + 17 * depthScale, shoulderY, 0.95],
    [cx - 26 * depthScale, shoulderY + 26 * depthScale - armWave * 0.4 - armLift * 0.7, 0.92],
    [cx + 26 * depthScale, shoulderY + 26 * depthScale + armWave * 0.4 - armLift * 0.7, 0.92],
    [cx - 30 * depthScale, shoulderY + 48 * depthScale - armWave - armLift * 1.4, 0.89],
    [cx + 30 * depthScale, shoulderY + 48 * depthScale + armWave - armLift * 1.4, 0.89],
    [cx - 11 * depthScale, hipY, 0.94],
    [cx + 11 * depthScale, hipY, 0.94],
    [cx - 12 * depthScale - jumpRatio * 5 * depthScale, kneeY, 0.92],
    [cx + 12 * depthScale + jumpRatio * 5 * depthScale, kneeY, 0.92],
    [cx - 13 * depthScale, footY - tuckPx * 0.3, 0.91],
    [cx + 13 * depthScale, footY - tuckPx * 0.3, 0.91],
  ];

  return {
    foot: [cx, footY],
    bbox: [cx - w / 2, footY - h, cx + w / 2, footY],
    keypoints,
  };
}

export function createDemoFormationDocument(): FormationDocument {
  const fps = 24;
  const durationSec = 24;
  const frameCount = fps * durationSec;
  const segmentSec = 6;
  const holdSec = 3.2;

  const trackMemberMap: Record<string, string> = {};
  IKIZULIVE_ROSTER.forEach((member, idx) => {
    trackMemberMap[String(idx + 1)] = member.id;
  });

  const frames: FrameData[] = [];
  for (let i = 0; i < frameCount; i++) {
    const t = i / fps;
    const segIdx = Math.min(FORMATIONS.length - 1, Math.floor(t / segmentSec));
    const nextIdx = (segIdx + 1) % FORMATIONS.length;
    const localT = t - segIdx * segmentSec;
    const moveProgress =
      localT <= holdSec ? 0 : smoothstep((localT - holdSec) / (segmentSec - holdSec));

    const dancers: DancerObservation[] = IKIZULIVE_ROSTER.map((member, mIdx) => {
      const a = FORMATIONS[segIdx][mIdx];
      const b = FORMATIONS[nextIdx][mIdx];
      const microX = Math.sin(t * 2.1 + mIdx * 0.8) * 0.08;
      const microY = Math.cos(t * 1.7 + mIdx * 0.6) * 0.06;
      const x = a[0] + (b[0] - a[0]) * moveProgress + microX;
      const y = a[1] + (b[1] - a[1]) * moveProgress + microY;
      const z = jumpHeightAt(t, mIdx);
      const dx = (b[0] - a[0]) * (moveProgress > 0 && moveProgress < 1 ? 1 : 0);
      const dy = (b[1] - a[1]) * (moveProgress > 0 && moveProgress < 1 ? 1 : 0);
      const heading = Math.hypot(dx, dy) > 0.05 ? Math.atan2(dy, dx) : -Math.PI / 2;
      const projected = projectStageToImage(x, y, z, t * 4.5 + mIdx * 0.7);

      return {
        track_id: mIdx + 1,
        member_id: member.id,
        x,
        y,
        z,
        is_airborne: z > 0.04,
        raw_x: x,
        raw_y: y,
        heading,
        bbox: projected.bbox,
        foot_uv: projected.foot,
        keypoints: projected.keypoints,
        confidence: 0.96,
      };
    });

    frames.push({
      frame_idx: i,
      t,
      dancers,
    });
  }

  const bpm = 160;
  const beatDur = 60 / bpm;
  const totalBeats = Math.round(durationSec / beatDur);
  const beats: number[] = [];
  const beatPositions: number[] = [];
  const downbeats: number[] = [];

  for (let b = 0; b < totalBeats; b++) {
    const bt = Number((b * beatDur).toFixed(4));
    const pos = (b % 4) + 1;
    beats.push(bt);
    beatPositions.push(pos);
    if (pos === 1) {
      downbeats.push(bt);
    }
  }

  const barCount = Math.floor(totalBeats / 8);
  const bars8Count = Array.from({ length: barCount }, (_, idx) => {
    const startSec = Number((idx * 8 * beatDur).toFixed(4));
    const endSec = Number(((idx + 1) * 8 * beatDur).toFixed(4));
    return {
      index: idx + 1,
      start_sec: startSec,
      end_sec: endSec,
      label: `Bar ${idx + 1}`,
    };
  });

  const segments = [
    { label: "intro", start: 0, end: 6 },
    { label: "verse", start: 6, end: 12 },
    { label: "chorus", start: 12, end: 24 },
  ];

  const rmsSamples = durationSec * 30;
  const rms30hz: number[] = [];
  for (let i = 0; i < rmsSamples; i++) {
    const t = i / 30;
    const base = t < 6 ? 0.28 + (t / 6) * 0.16 : t < 12 ? 0.52 : 0.78;
    const beatPhase = (t / beatDur) % 1;
    const kick = Math.exp(-beatPhase * 5.2) * (t < 6 ? 0.14 : 0.24);
    const shimmer = Math.sin(t * 7.3) * 0.04 + Math.cos(t * 13.1) * 0.03;
    rms30hz.push(Number(Math.max(0.08, Math.min(0.98, base + kick + shimmer)).toFixed(3)));
  }

  return {
    schema_version: "1.0.0",
    video: {
      title: "IKIZULIVE Synthetic 10-Member Demo",
      source_url: null,
      filename: "demo_formation.mp4",
      fps,
      width: 1280,
      height: 720,
      duration_sec: durationSec,
      frame_count: frameCount,
      sample_stride: 1,
    },
    stage: {
      width_m: 10,
      depth_m: 6,
      numbering_step_m: 1,
      homography: {
        matrix: [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
        image_points: [
          [240, 620],
          [1040, 620],
          [940, 380],
          [340, 380],
        ],
        stage_points: [
          [-5, 0],
          [5, 0],
          [5, 6],
          [-5, 6],
        ],
        calibrated: true,
      },
    },
    audio: {
      bpm,
      downbeat_offset_sec: 0,
      beats,
      downbeats,
      beat_positions: beatPositions,
      segments,
      rms_30hz: rms30hz,
      bars_8count: bars8Count,
      formations: [
        { id: "f1", start_sec: 0, end_sec: 6, bar_start: 1, bar_end: 2, kind: "hold", label: "V-Formation" },
        { id: "f2", start_sec: 6, end_sec: 12, bar_start: 3, bar_end: 4, kind: "hold", label: "Twin Pair" },
        { id: "f3", start_sec: 12, end_sec: 18, bar_start: 5, bar_end: 6, kind: "hold", label: "Diamond" },
        { id: "f4", start_sec: 18, end_sec: 24, bar_start: 7, bar_end: 8, kind: "hold", label: "Wide Spread" },
      ],
    },
    roster: IKIZULIVE_ROSTER,
    track_member_map: trackMemberMap,
    frames,
    conflicts: [],
  };
}
