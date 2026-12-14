import type { DancerObservation, FormationDocument, Vec3 } from "@shared/schema/formation.ts";
import { findBracketFrames } from "./formationLookup";
import { finalizeSkeleton, headingToFacing, type Skeleton3D } from "./pose3d";
import { buildCompleteSkeleton3D } from "./stablePose";

const BLEND_SEC = 0.3;
const SAMPLES = 9;
const JOINT_COUNT = 17;

const boundaryCache = new WeakMap<object, Map<number, number[]>>();

function isObserved(d: DancerObservation | undefined): boolean {
  return d !== undefined && d.visible !== false && !d.occluded;
}

function boundaryTimes(doc: FormationDocument, trackId: number): number[] {
  let perTrack = boundaryCache.get(doc.frames);
  if (!perTrack) {
    perTrack = new Map();
    boundaryCache.set(doc.frames, perTrack);
  }
  const cached = perTrack.get(trackId);
  if (cached) return cached;
  const times: number[] = [];
  let prevState: boolean | null = null;
  let prevT = 0;
  for (const frame of doc.frames) {
    const state = isObserved(frame.dancers.find((d) => d.track_id === trackId));
    if (prevState !== null && state !== prevState) times.push((prevT + frame.t) / 2);
    prevState = state;
    prevT = frame.t;
  }
  perTrack.set(trackId, times);
  return times;
}

function distanceToNearest(times: number[], t: number): number {
  let lo = 0;
  let hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  const after = lo < times.length ? times[lo] - t : Infinity;
  const before = lo > 0 ? t - times[lo - 1] : Infinity;
  return Math.min(after, before);
}

function jointsAt(
  doc: FormationDocument,
  dancer: DancerObservation,
  t: number,
  mirror: boolean,
): Vec3[] {
  const { prev, next, alpha } = findBracketFrames(doc.frames, t);
  const at = (frame: typeof prev) =>
    frame?.dancers.find((d) => d.track_id === dancer.track_id && d.visible !== false) ?? dancer;
  const a = buildCompleteSkeleton3D(doc, at(prev), prev?.t ?? t, mirror).joints;
  if (!next || next === prev || alpha === 0) return a;
  const b = buildCompleteSkeleton3D(doc, at(next), next.t, mirror).joints;
  return a.map((p, j) => [
    p[0] + (b[j][0] - p[0]) * alpha,
    p[1] + (b[j][1] - p[1]) * alpha,
    p[2] + (b[j][2] - p[2]) * alpha,
  ]);
}

export function buildPresentedSkeleton3D(
  doc: FormationDocument,
  dancer: DancerObservation,
  t: number,
  mirror: boolean,
): Skeleton3D {
  const base = buildCompleteSkeleton3D(doc, dancer, t, mirror);
  const distance = distanceToNearest(boundaryTimes(doc, dancer.track_id), t);
  if (distance >= BLEND_SEC) return base;
  const half = BLEND_SEC - distance;
  const sum: Vec3[] = Array.from({ length: JOINT_COUNT }, () => [0, 0, 0]);
  for (let s = 0; s < SAMPLES; s++) {
    const ts = t - half + (2 * half * s) / (SAMPLES - 1);
    const joints = jointsAt(doc, dancer, ts, mirror);
    for (let j = 0; j < JOINT_COUNT; j++) {
      sum[j][0] += joints[j][0];
      sum[j][1] += joints[j][1];
      sum[j][2] += joints[j][2];
    }
  }
  const joints = sum.map((p) => [p[0] / SAMPLES, p[1] / SAMPLES, p[2] / SAMPLES] as Vec3);
  return finalizeSkeleton(
    joints,
    new Array<boolean>(JOINT_COUNT).fill(true),
    headingToFacing(dancer.heading, mirror),
    mirror,
    base.fromPose3D,
  );
}
