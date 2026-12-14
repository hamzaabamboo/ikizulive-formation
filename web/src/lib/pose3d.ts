import type { DancerObservation, Vec3 } from "@shared/schema/formation.ts";

export type { Vec3 };

export const H36M = {
  PELVIS: 0,
  R_HIP: 1,
  R_KNEE: 2,
  R_ANKLE: 3,
  L_HIP: 4,
  L_KNEE: 5,
  L_ANKLE: 6,
  SPINE: 7,
  THORAX: 8,
  NECK: 9,
  HEAD_TOP: 10,
  L_SHOULDER: 11,
  L_ELBOW: 12,
  L_WRIST: 13,
  R_SHOULDER: 14,
  R_ELBOW: 15,
  R_WRIST: 16,
} as const;

export interface Skeleton3D {
  joints: Vec3[];
  jointVisible: boolean[];
  torsoRight: Vec3;
  torsoUp: Vec3;
  torsoForward: Vec3;
  headCenter: Vec3;
  headRadius: number;
  headRight: Vec3;
  headUp: Vec3;
  headForward: Vec3;
  facingDir: Vec3;
  fromPose3D: boolean;
}

const CONF_THRESHOLD = 0.3;

const NEUTRAL_COCO_JOINTS: readonly Vec3[] = [
  [0.0, 1.52, 0.06],
  [0.035, 1.55, 0.05],
  [-0.035, 1.55, 0.05],
  [0.075, 1.53, 0.0],
  [-0.075, 1.53, 0.0],
  [0.165, 1.33, 0.0],
  [-0.165, 1.33, 0.0],
  [0.24, 1.08, 0.03],
  [-0.24, 1.08, 0.03],
  [0.28, 0.85, 0.08],
  [-0.28, 0.85, 0.08],
  [0.095, 0.86, 0.0],
  [-0.095, 0.86, 0.0],
  [0.105, 0.45, 0.04],
  [-0.105, 0.45, 0.04],
  [0.115, 0.04, 0.0],
  [-0.115, 0.04, 0.0],
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function mid(a: Vec3, b: Vec3): Vec3 {
  return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
}

function lerp3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function len3(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a: Vec3, fallback: Vec3): Vec3 {
  const l = len3(a);
  if (l > 1e-5) {
    return [a[0] / l, a[1] / l, a[2] / l];
  }
  return fallback;
}

function limitTilt(dir: Vec3, ref: Vec3, maxRad: number): Vec3 {
  const cosA = dot(dir, ref);
  if (cosA >= Math.cos(maxRad)) return dir;
  const perp = normalize(sub(dir, scale(ref, cosA)), [0, 0, 1]);
  return normalize(add(scale(ref, Math.cos(maxRad)), scale(perp, Math.sin(maxRad))), ref);
}

const MAX_NECK_TILT = (20 * Math.PI) / 180;
const MAX_HEAD_TILT = (25 * Math.PI) / 180;

function isConfident(
  kp: [number, number, number] | undefined,
): kp is [number, number, number] {
  return (
    kp !== undefined &&
    Number.isFinite(kp[0]) &&
    Number.isFinite(kp[1]) &&
    kp[2] >= CONF_THRESHOLD
  );
}

export function hasValidPose3D(pose: Vec3[] | undefined): pose is Vec3[] {
  if (!Array.isArray(pose) || pose.length !== 17) return false;
  for (let i = 0; i < 17; i++) {
    const p = pose[i];
    if (
      !Array.isArray(p) ||
      p.length !== 3 ||
      !Number.isFinite(p[0]) ||
      !Number.isFinite(p[1]) ||
      !Number.isFinite(p[2])
    ) {
      return false;
    }
  }
  return true;
}

export function headingToFacing(heading: number, mirror: boolean): Vec3 {
  const h = Number.isFinite(heading) ? heading : -Math.PI / 2;
  const rawCos = Math.cos(h);
  const rawSin = Math.sin(h);
  const fx = mirror ? -rawCos : rawCos;
  const fz = -rawSin;
  return normalize([fx, 0, fz], [0, 0, 1]);
}

export function computeJointVisibility(dancer: DancerObservation): boolean[] {
  if (dancer.occluded === true) {
    return new Array<boolean>(17).fill(false);
  }
  const kps = dancer.keypoints;
  if (!Array.isArray(kps) || kps.length < 17) {
    return new Array<boolean>(17).fill(false);
  }

  const lAnkle = isConfident(kps[15]);
  const rAnkle = isConfident(kps[16]);
  const lKnee = isConfident(kps[13]);
  const rKnee = isConfident(kps[14]);
  const lHip = isConfident(kps[11]);
  const rHip = isConfident(kps[12]);
  const pelvis = lHip || rHip;

  const lSh = isConfident(kps[5]);
  const rSh = isConfident(kps[6]);
  const thorax = lSh || rSh;
  const spine = pelvis && thorax;

  const lElb = isConfident(kps[7]);
  const lWri = isConfident(kps[9]);
  const rElb = isConfident(kps[8]);
  const rWri = isConfident(kps[10]);

  const head =
    isConfident(kps[0]) ||
    isConfident(kps[1]) ||
    isConfident(kps[2]) ||
    isConfident(kps[3]) ||
    isConfident(kps[4]) ||
    thorax;

  const vis = new Array<boolean>(17).fill(false);
  vis[H36M.PELVIS] = pelvis;
  vis[H36M.R_HIP] = rHip;
  vis[H36M.R_KNEE] = rKnee;
  vis[H36M.R_ANKLE] = rAnkle;
  vis[H36M.L_HIP] = lHip;
  vis[H36M.L_KNEE] = lKnee;
  vis[H36M.L_ANKLE] = lAnkle;
  vis[H36M.SPINE] = spine;
  vis[H36M.THORAX] = thorax;
  vis[H36M.NECK] = head;
  vis[H36M.HEAD_TOP] = head;
  vis[H36M.L_SHOULDER] = lSh;
  vis[H36M.L_ELBOW] = lElb;
  vis[H36M.L_WRIST] = lWri;
  vis[H36M.R_SHOULDER] = rSh;
  vis[H36M.R_ELBOW] = rElb;
  vis[H36M.R_WRIST] = rWri;
  return vis;
}

const LOWER_BODY_JOINTS = [
  H36M.L_ANKLE,
  H36M.R_ANKLE,
  H36M.L_KNEE,
  H36M.R_KNEE,
  H36M.PELVIS,
  H36M.L_HIP,
  H36M.R_HIP,
] as const;

export function finalizeSkeleton(
  joints: Vec3[],
  jointVisible: boolean[],
  fallbackFacing: Vec3,
  mirror: boolean,
  fromPose3D: boolean,
): Skeleton3D {
  let minLowerY = Infinity;
  for (const idx of LOWER_BODY_JOINTS) {
    if (jointVisible[idx] && Number.isFinite(joints[idx][1])) {
      if (joints[idx][1] < minLowerY) {
        minLowerY = joints[idx][1];
      }
    }
  }
  const groundRefY = minLowerY < Infinity ? minLowerY : 0.04;
  const yShift = 0.04 - groundRefY;
  for (let i = 0; i < 17; i++) {
    joints[i][1] += yShift;
  }

  const pelvis = joints[H36M.PELVIS];
  const thorax = joints[H36M.THORAX];
  const lShoulder = joints[H36M.L_SHOULDER];
  const rShoulder = joints[H36M.R_SHOULDER];

  const torsoUp = normalize(sub(thorax, pelvis), [0, 1, 0]);
  const shoulderSpan = mirror
    ? sub(rShoulder, lShoulder)
    : sub(lShoulder, rShoulder);

  let rawForward = cross(shoulderSpan, torsoUp);
  if (len3(rawForward) < 1e-4) {
    const proj = sub(fallbackFacing, scale(torsoUp, dot(fallbackFacing, torsoUp)));
    rawForward = len3(proj) > 1e-4 ? proj : fallbackFacing;
  }
  const torsoForward = normalize(rawForward, fallbackFacing);
  const torsoRight = normalize(cross(torsoUp, torsoForward), [1, 0, 0]);

  const thoraxToNeck = sub(joints[H36M.NECK], thorax);
  const neckLen = clamp(len3(thoraxToNeck), 0.06, 0.12);
  const neck = add(thorax, scale(limitTilt(normalize(thoraxToNeck, torsoUp), torsoUp, MAX_NECK_TILT), neckLen));
  joints[H36M.NECK] = neck;
  const neckToTop = sub(joints[H36M.HEAD_TOP], neck);
  const rawHeadLen = len3(neckToTop);
  const headUp = limitTilt(
    rawHeadLen > 0.08 ? normalize(neckToTop, torsoUp) : torsoUp,
    torsoUp,
    MAX_HEAD_TILT,
  );
  joints[H36M.HEAD_TOP] = add(neck, scale(headUp, Math.max(rawHeadLen, 0.12)));
  const headSpan = rawHeadLen > 0.08 ? clamp(rawHeadLen * 1.7, 0.21, 0.26) : 0.23;
  const headCenter = add(neck, scale(headUp, headSpan * 0.54));
  const headRadius = clamp(headSpan * 0.46, 0.098, 0.12);

  const forwardProj = sub(
    torsoForward,
    scale(headUp, dot(torsoForward, headUp)),
  );
  const headForward = normalize(forwardProj, torsoForward);
  const headRight = normalize(cross(headUp, headForward), torsoRight);
  const facingDir = normalize(
    [torsoForward[0], 0, torsoForward[2]],
    fallbackFacing,
  );

  return {
    joints,
    jointVisible,
    torsoRight,
    torsoUp,
    torsoForward,
    headCenter,
    headRadius,
    headRight,
    headUp,
    headForward,
    facingDir,
    fromPose3D,
  };
}

function buildFallbackH36MJoints(
  dancer: DancerObservation,
  mirror: boolean,
): Vec3[] {
  const h = Number.isFinite(dancer.heading) ? dancer.heading : -Math.PI / 2;
  const uFx = Math.cos(h);
  const uFz = -Math.sin(h);
  const uLen = Math.hypot(uFx, uFz) || 1;
  const fx = uFx / uLen;
  const fz = uFz / uLen;

  const kps = dancer.keypoints ?? [];
  const bboxH =
    dancer.bbox && Number.isFinite(dancer.bbox[3] - dancer.bbox[1])
      ? Math.max(24, dancer.bbox[3] - dancer.bbox[1])
      : 180;
  const bboxScale = 1.62 / bboxH;

  const ankleVs: number[] = [];
  if (isConfident(kps[15])) ankleVs.push(kps[15][1]);
  if (isConfident(kps[16])) ankleVs.push(kps[16][1]);

  const lowerVs: number[] = [];
  for (const idx of [11, 12, 13, 14, 15, 16]) {
    if (isConfident(kps[idx])) lowerVs.push(kps[idx][1]);
  }
  const footV =
    lowerVs.length > 0
      ? Math.max(...lowerVs)
      : Number.isFinite(dancer.foot_uv?.[1])
        ? dancer.foot_uv[1]
        : dancer.bbox?.[3] ?? 600;

  const centerCandidates: number[] = [];
  if (isConfident(kps[11])) centerCandidates.push(kps[11][0]);
  if (isConfident(kps[12])) centerCandidates.push(kps[12][0]);
  if (centerCandidates.length === 0) {
    if (isConfident(kps[5])) centerCandidates.push(kps[5][0]);
    if (isConfident(kps[6])) centerCandidates.push(kps[6][0]);
  }
  const centerU =
    centerCandidates.length > 0
      ? centerCandidates.reduce((s, u) => s + u, 0) / centerCandidates.length
      : Number.isFinite(dancer.foot_uv?.[0])
        ? dancer.foot_uv[0]
        : dancer.bbox
          ? (dancer.bbox[0] + dancer.bbox[2]) / 2
          : 640;

  const shoulderSamples: [number, number][] = [];
  if (isConfident(kps[5])) shoulderSamples.push([kps[5][0], kps[5][1]]);
  if (isConfident(kps[6])) shoulderSamples.push([kps[6][0], kps[6][1]]);

  const hipSamples: [number, number][] = [];
  if (isConfident(kps[11])) hipSamples.push([kps[11][0], kps[11][1]]);
  if (isConfident(kps[12])) hipSamples.push([kps[12][0], kps[12][1]]);

  let mPerPx = bboxScale;
  if (shoulderSamples.length > 0 && hipSamples.length > 0) {
    const shU =
      shoulderSamples.reduce((s, p) => s + p[0], 0) / shoulderSamples.length;
    const shV =
      shoulderSamples.reduce((s, p) => s + p[1], 0) / shoulderSamples.length;
    const hpU = hipSamples.reduce((s, p) => s + p[0], 0) / hipSamples.length;
    const hpV = hipSamples.reduce((s, p) => s + p[1], 0) / hipSamples.length;
    const torsoPx = Math.hypot(hpU - shU, hpV - shV);
    if (torsoPx > 12) {
      mPerPx = clamp(0.47 / torsoPx, 0.72 * bboxScale, 1.38 * bboxScale);
    }
  } else if (ankleVs.length > 0 && isConfident(kps[0])) {
    const headToAnklePx = footV - kps[0][1];
    if (headToAnklePx > 20) {
      mPerPx = clamp(1.48 / headToAnklePx, 0.78 * bboxScale, 1.28 * bboxScale);
    }
  }

  const coco: Vec3[] = new Array(17);
  for (let i = 0; i < 17; i++) {
    const kp = kps[i];
    const [nx, ny, nz] = NEUTRAL_COCO_JOINTS[i];
    if (isConfident(kp)) {
      const dxPx = kp[0] - centerU;
      const x = (mirror ? -dxPx : dxPx) * mPerPx;
      const y = (footV - kp[1]) * mPerPx + 0.04;
      let z = nz * fz;

      if (i === 5 || i === 6 || i === 11 || i === 12) {
        const isLeft = i === 5 || i === 11;
        const localX = isLeft ? 0.14 : -0.14;
        z += -localX * fx * 0.65;
      } else if (i === 9 || i === 10) {
        const armLift = Math.max(0, y - 1.15);
        z += armLift * 0.22 * fz;
      }

      coco[i] = [x, y, z];
    } else {
      const rotX = nx * fz + nz * fx;
      const rotZ = -nx * fx + nz * fz;
      coco[i] = [mirror ? -rotX : rotX, ny, rotZ];
    }
  }

  const pelvis = mid(coco[11], coco[12]);
  const shoulderMid = mid(coco[5], coco[6]);
  const thorax = lerp3(pelvis, shoulderMid, 0.9);
  const spine = lerp3(pelvis, thorax, 0.48);
  const neck: Vec3 = [shoulderMid[0], shoulderMid[1] + 0.06, shoulderMid[2]];

  const headPts: Vec3[] = [];
  for (let i = 0; i <= 4; i++) {
    if (isConfident(kps[i])) headPts.push(coco[i]);
  }
  let headTop: Vec3;
  if (headPts.length > 0) {
    const avgX = headPts.reduce((s, p) => s + p[0], 0) / headPts.length;
    const avgY = headPts.reduce((s, p) => s + p[1], 0) / headPts.length;
    const avgZ = headPts.reduce((s, p) => s + p[2], 0) / headPts.length;
    headTop = [
      avgX,
      Math.max(neck[1] + 0.2, avgY + 0.11),
      avgZ,
    ];
  } else {
    headTop = [neck[0], neck[1] + 0.23, neck[2]];
  }

  return [
    pelvis,
    coco[12],
    coco[14],
    coco[16],
    coco[11],
    coco[13],
    coco[15],
    spine,
    thorax,
    neck,
    headTop,
    coco[5],
    coco[7],
    coco[9],
    coco[6],
    coco[8],
    coco[10],
  ];
}

export function buildSkeleton3D(
  dancer: DancerObservation,
  mirror: boolean,
): Skeleton3D {
  const fallbackFacing = headingToFacing(dancer.heading, mirror);
  if (dancer.pose_stable === true && hasValidPose3D(dancer.pose_3d)) {
    const joints: Vec3[] = dancer.pose_3d.map((p) => [mirror ? -p[0] : p[0], p[1], p[2]]);
    return finalizeSkeleton(joints, new Array<boolean>(17).fill(true), fallbackFacing, mirror, true);
  }

  const jointVisible = computeJointVisibility(dancer);

  if (hasValidPose3D(dancer.pose_3d)) {
    const joints: Vec3[] = dancer.pose_3d.map((p) => [
      mirror ? -p[0] : p[0],
      p[1],
      p[2],
    ]);
    return finalizeSkeleton(joints, jointVisible, fallbackFacing, mirror, true);
  }

  const joints = buildFallbackH36MJoints(dancer, mirror);
  return finalizeSkeleton(joints, jointVisible, fallbackFacing, mirror, false);
}
