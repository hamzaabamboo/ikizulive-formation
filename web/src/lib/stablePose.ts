import type {
  DancerObservation,
  FormationDocument,
  Vec3,
} from "@shared/schema/formation.ts";
import { findBracketFrames } from "./formationLookup";
import {
  buildSkeleton3D,
  finalizeSkeleton,
  hasValidPose3D,
  headingToFacing,
  type Skeleton3D,
} from "./pose3d";

const KERNEL = [1, 2, 3, 2, 1] as const;
const KERNEL_SUM = 9;
const HALF = 2;
const MAX_BRIDGE = 2;
const JOINT_COUNT = 17;
const CACHE_LIMIT = 1024;
const SMOOTH_CACHE_LIMIT = 512;
const HOLD_SEARCH_FRAMES = 900;

const skeletonCaches = new WeakMap<object, Map<string, Skeleton3D | null>>();
const smoothCaches = new WeakMap<object, Map<string, Smoothed | null>>();
const referenceIndexes = new WeakMap<object, Map<number, number[]>>();
const activeRanges = new WeakMap<object, { first: number; last: number } | null>();
const trackLists = new WeakMap<object, number[]>();

function cachedSkeleton(
  doc: FormationDocument,
  kind: "c" | "r",
  trackId: number,
  frameIndex: number,
  mirror: boolean,
): Skeleton3D | null {
  let cache = skeletonCaches.get(doc.frames);
  if (!cache) {
    cache = new Map();
    skeletonCaches.set(doc.frames, cache);
  }
  const key = `${kind}:${trackId}:${frameIndex}:${mirror ? 1 : 0}`;
  if (cache.has(key)) return cache.get(key) ?? null;
  const dancer = doc.frames[frameIndex].dancers.find((d) => d.track_id === trackId);
  const observed = dancer !== undefined && dancer.visible !== false && !dancer.occluded;
  const usable = observed && (kind === "c" || hasValidPose3D(dancer.pose_3d));
  const skeleton = usable ? buildSkeleton3D(dancer, mirror) : null;
  if (cache.size >= CACHE_LIMIT) cache.delete(cache.keys().next().value as string);
  cache.set(key, skeleton);
  return skeleton;
}

function referenceIndex(doc: FormationDocument, trackId: number): number[] {
  let perTrack = referenceIndexes.get(doc.frames);
  if (!perTrack) {
    perTrack = new Map();
    referenceIndexes.set(doc.frames, perTrack);
  }
  let index = perTrack.get(trackId);
  if (!index) {
    const built: number[] = [];
    doc.frames.forEach((frame, i) => {
      const d = frame.dancers.find((x) => x.track_id === trackId);
      if (d && d.visible !== false && !d.occluded && hasValidPose3D(d.pose_3d)) built.push(i);
    });
    perTrack.set(trackId, built);
    index = built;
  }
  return index;
}

function lerpVec(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function bridgeGaps(samples: (Vec3 | null)[]): (Vec3 | null)[] {
  const out = samples.slice();
  let i = 0;
  while (i < out.length) {
    if (out[i] !== null) {
      i++;
      continue;
    }
    let j = i;
    while (j < out.length && out[j] === null) j++;
    const before = i - 1 >= 0 ? out[i - 1] : null;
    const after = j < out.length ? out[j] : null;
    if (before && after && j - i <= MAX_BRIDGE) {
      for (let k = i; k < j; k++) out[k] = lerpVec(before, after, (k - i + 1) / (j - i + 1));
    }
    i = j;
  }
  return out;
}

interface Smoothed {
  joints: (Vec3 | null)[];
  support: number[];
  fromPose3D: boolean;
}

function smoothAround(
  doc: FormationDocument,
  trackId: number,
  center: number,
  mirror: boolean,
): Smoothed | null {
  let cache = smoothCaches.get(doc.frames);
  if (!cache) {
    cache = new Map();
    smoothCaches.set(doc.frames, cache);
  }
  const key = `${trackId}:${center}:${mirror ? 1 : 0}`;
  if (cache.has(key)) return cache.get(key) ?? null;
  const result = computeSmoothAround(doc, trackId, center, mirror);
  if (cache.size >= SMOOTH_CACHE_LIMIT) cache.delete(cache.keys().next().value as string);
  cache.set(key, result);
  return result;
}

function computeSmoothAround(
  doc: FormationDocument,
  trackId: number,
  center: number,
  mirror: boolean,
): Smoothed | null {
  const reach = HALF + MAX_BRIDGE;
  const wide: (Skeleton3D | null)[] = [];
  for (let k = -reach; k <= reach; k++) {
    const idx = center + k;
    wide.push(idx >= 0 && idx < doc.frames.length ? cachedSkeleton(doc, "c", trackId, idx, mirror) : null);
  }
  const frames = wide.slice(MAX_BRIDGE, MAX_BRIDGE + KERNEL.length);
  if (frames.every((s) => s === null)) return null;

  let pose3dWeight = 0;
  let contributors = 0;
  frames.forEach((s, k) => {
    if (!s) return;
    contributors += KERNEL[k];
    if (s.fromPose3D) pose3dWeight += KERNEL[k];
  });

  const joints: (Vec3 | null)[] = [];
  const support: number[] = [];
  for (let j = 0; j < JOINT_COUNT; j++) {
    const samples = bridgeGaps(
      wide.map((s) => (s && (s.fromPose3D || s.jointVisible[j]) ? s.joints[j] : null)),
    ).slice(MAX_BRIDGE, MAX_BRIDGE + KERNEL.length);
    let w = 0;
    let x = 0;
    let y = 0;
    let z = 0;
    samples.forEach((p, k) => {
      if (!p) return;
      w += KERNEL[k];
      x += KERNEL[k] * p[0];
      y += KERNEL[k] * p[1];
      z += KERNEL[k] * p[2];
    });
    joints.push(w > 0 ? [x / w, y / w, z / w] : null);
    support.push(Math.min(1, w / KERNEL_SUM));
  }
  return { joints, support, fromPose3D: pose3dWeight * 2 > contributors };
}

function referenceJoints(
  doc: FormationDocument,
  trackId: number,
  frameIdx: number,
  t: number,
  mirror: boolean,
): Vec3[] | null {
  const index = referenceIndex(doc, trackId);
  if (index.length === 0) return null;
  let lo = 0;
  let hi = index.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (index[mid] > frameIdx) hi = mid;
    else lo = mid + 1;
  }
  const before = lo > 0 ? index[lo - 1] : -1;
  const after = lo < index.length ? index[lo] : -1;
  const sb = before >= 0 ? cachedSkeleton(doc, "r", trackId, before, mirror) : null;
  const sa = after >= 0 ? cachedSkeleton(doc, "r", trackId, after, mirror) : null;
  if (sb && sa) {
    const tb = doc.frames[before].t;
    const ta = doc.frames[after].t;
    const alpha = ta - tb > 1e-6 ? Math.max(0, Math.min(1, (t - tb) / (ta - tb))) : 0;
    return sb.joints.map((p, j) => lerpVec(p, sa.joints[j], alpha));
  }
  const only = sb ?? sa;
  return only ? only.joints.map((p) => [...p] as Vec3) : null;
}

export function buildCompleteSkeleton3D(
  doc: FormationDocument,
  dancer: DancerObservation,
  t: number,
  mirror: boolean,
): Skeleton3D {
  const raw = buildSkeleton3D(dancer, mirror);
  if (dancer.pose_stable === true || doc.frames.length === 0) return raw;

  const { prev, next, alpha } = findBracketFrames(doc.frames, t);
  if (!prev) return raw;
  const prevIdx = doc.frames[prev.frame_idx] === prev ? prev.frame_idx : doc.frames.indexOf(prev);
  const nextIdx = next && next !== prev ? prevIdx + 1 : prevIdx;

  const a = smoothAround(doc, dancer.track_id, prevIdx, mirror);
  const b = nextIdx === prevIdx ? a : smoothAround(doc, dancer.track_id, nextIdx, mirror);
  const reference = referenceJoints(doc, dancer.track_id, prevIdx, t, mirror);

  const joints: Vec3[] = [];
  for (let j = 0; j < JOINT_COUNT; j++) {
    const pa = a?.joints[j] ?? null;
    const pb = b?.joints[j] ?? null;
    const sa = a?.support[j] ?? 0;
    const sb = b?.support[j] ?? 0;
    const observed: Vec3 | null = pa && pb ? lerpVec(pa, pb, alpha) : (pa ?? pb);
    const support = Math.max(0, Math.min(1, sa + (sb - sa) * alpha));
    const fill = reference ? reference[j] : null;
    if (observed && fill) joints.push(lerpVec(fill, observed, support));
    else joints.push([...(observed ?? fill ?? raw.joints[j])] as Vec3);
  }
  const smoothed = a && b ? (alpha < 0.5 ? a : b) : (a ?? b);
  const fromPose3D = reference !== null || (smoothed?.fromPose3D ?? raw.fromPose3D);
  return finalizeSkeleton(
    joints,
    new Array<boolean>(JOINT_COUNT).fill(true),
    headingToFacing(dancer.heading, mirror),
    mirror,
    fromPose3D,
  );
}

function trackIds(doc: FormationDocument): number[] {
  let ids = trackLists.get(doc.frames);
  if (!ids) {
    const set = new Set<number>();
    for (const frame of doc.frames) for (const d of frame.dancers) set.add(d.track_id);
    ids = [...set].sort((x, y) => x - y);
    trackLists.set(doc.frames, ids);
  }
  return ids;
}

function activeRange(doc: FormationDocument): { first: number; last: number } | null {
  if (activeRanges.has(doc.frames)) return activeRanges.get(doc.frames) ?? null;
  let first = -1;
  let last = -1;
  doc.frames.forEach((frame, i) => {
    if (frame.dancers.some((d) => d.visible !== false)) {
      if (first < 0) first = i;
      last = i;
    }
  });
  const range = first < 0 ? null : { first, last };
  activeRanges.set(doc.frames, range);
  return range;
}

function heldDancer(
  doc: FormationDocument,
  trackId: number,
  frameIdx: number,
): DancerObservation | null {
  for (let step = 0; step <= HOLD_SEARCH_FRAMES; step++) {
    const candidates = step === 0 ? [frameIdx] : [frameIdx - step, frameIdx + step];
    for (const i of candidates) {
      if (i < 0 || i >= doc.frames.length) continue;
      const d = doc.frames[i].dancers.find((x) => x.track_id === trackId);
      if (d && d.visible !== false) return { ...d, occluded: true };
    }
  }
  return null;
}

export function presentationDancers(
  doc: FormationDocument,
  t: number,
  dancers: DancerObservation[],
): { dancers: DancerObservation[]; poseTime: number } {
  const range = activeRange(doc);
  if (!range) return { dancers, poseTime: t };
  const tFirst = doc.frames[range.first].t;
  const tLast = doc.frames[range.last].t;
  const poseTime = Math.max(tFirst, Math.min(tLast, t));
  const outside = t < tFirst || t > tLast;
  const anchorIdx = t < tFirst ? range.first : range.last;
  const shown = outside ? [] : dancers.slice();
  const have = new Set(shown.map((d) => d.track_id));
  const nowIdx = outside ? anchorIdx : (findBracketFrames(doc.frames, t).prev?.frame_idx ?? anchorIdx);
  for (const id of trackIds(doc)) {
    if (have.has(id)) continue;
    const held = heldDancer(doc, id, nowIdx);
    if (held) shown.push(held);
  }
  return { dancers: shown, poseTime };
}
