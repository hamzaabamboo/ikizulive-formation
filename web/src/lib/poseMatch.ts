export type Point2 = [number, number];

const MEDIAPIPE_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

export const COCO = {
  L_SHOULDER: 5,
  R_SHOULDER: 6,
  L_ELBOW: 7,
  R_ELBOW: 8,
  L_WRIST: 9,
  R_WRIST: 10,
  L_HIP: 11,
  R_HIP: 12,
  L_KNEE: 13,
  R_KNEE: 14,
  L_ANKLE: 15,
  R_ANKLE: 16,
} as const;

export const SCORED_LIMBS: readonly [number, number][] = [
  [COCO.L_SHOULDER, COCO.L_ELBOW],
  [COCO.L_ELBOW, COCO.L_WRIST],
  [COCO.R_SHOULDER, COCO.R_ELBOW],
  [COCO.R_ELBOW, COCO.R_WRIST],
  [COCO.L_HIP, COCO.L_KNEE],
  [COCO.L_KNEE, COCO.L_ANKLE],
  [COCO.R_HIP, COCO.R_KNEE],
  [COCO.R_KNEE, COCO.R_ANKLE],
];

const MIN_CONFIDENCE = 0.3;

export interface Landmark {
  x: number;
  y: number;
  visibility?: number;
}

export function mediapipeToCoco(
  landmarks: Landmark[],
  { flipX, swapSides }: { flipX: boolean; swapSides: boolean },
): (Point2 | null)[] {
  return MEDIAPIPE_TO_COCO.map((_, cocoIdx) => {
    const lm = landmarks[MEDIAPIPE_TO_COCO[swapSides ? oppositeSide(cocoIdx) : cocoIdx]];
    if (!lm || (lm.visibility ?? 1) < MIN_CONFIDENCE) return null;
    return [flipX ? 1 - lm.x : lm.x, lm.y];
  });
}

function oppositeSide(cocoIdx: number): number {
  if (cocoIdx === 0) return 0;
  return cocoIdx % 2 === 1 ? cocoIdx + 1 : cocoIdx - 1;
}

export function cocoKeypointsToPoints(keypoints: number[][]): (Point2 | null)[] {
  return keypoints.map((kp) => (kp && kp[2] >= MIN_CONFIDENCE ? [kp[0], kp[1]] : null));
}

function direction(a: Point2 | null, b: Point2 | null): Point2 | null {
  if (!a || !b) return null;
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  return len > 1e-6 ? [dx / len, dy / len] : null;
}

export interface MatchResult {
  score: number;
  limbs: (number | null)[];
  compared: number;
}

export function scorePoseMatch(user: (Point2 | null)[], target: (Point2 | null)[]): MatchResult | null {
  const limbs = SCORED_LIMBS.map(([a, b]) => {
    const u = direction(user[a], user[b]);
    const t = direction(target[a], target[b]);
    if (!u || !t) return null;
    return (u[0] * t[0] + u[1] * t[1] + 1) / 2;
  });
  const valid = limbs.filter((v): v is number => v !== null);
  if (valid.length < 4) return null;
  const mean = valid.reduce((s, v) => s + v, 0) / valid.length;
  return { score: Math.round(mean * 100), limbs, compared: valid.length };
}
