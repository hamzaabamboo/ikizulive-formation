import type {
  DancerObservation,
  FormationDocument,
  FrameData,
  Member,
} from "@shared/schema/formation.ts";
import rosterData from "@shared/roster/ikizulive.json";

export const IKIZULIVE_ROSTER: Member[] = rosterData as Member[];

export interface StageBounds {
  minY: number;
  maxY: number;
}

export function computeStageYBounds(doc: FormationDocument): StageBounds {
  const depth = doc.stage.depth_m || 6;
  let observedMin = Infinity;
  let observedMax = -Infinity;
  for (const frame of doc.frames) {
    for (const d of frame.dancers) {
      if (d.y < observedMin) observedMin = d.y;
      if (d.y > observedMax) observedMax = d.y;
    }
  }
  if (observedMin < -0.5 && observedMax <= depth / 2 + 0.5) {
    return { minY: -depth / 2, maxY: depth / 2 };
  }
  return { minY: 0, maxY: depth };
}

export function resolveMemberId(
  dancer: Pick<DancerObservation, "track_id" | "member_id">,
  trackMemberMap: Record<string, string>,
): string | null {
  const mapped = trackMemberMap[String(dancer.track_id)];
  if (mapped !== undefined) {
    return mapped || null;
  }
  return dancer.member_id ?? null;
}

export function findBracketFrames(
  frames: FrameData[],
  t: number,
): { prev: FrameData | null; next: FrameData | null; alpha: number } {
  const n = frames.length;
  if (n === 0) return { prev: null, next: null, alpha: 0 };
  if (t <= frames[0].t) return { prev: frames[0], next: frames[0], alpha: 0 };
  if (t >= frames[n - 1].t) {
    return { prev: frames[n - 1], next: frames[n - 1], alpha: 0 };
  }

  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const prev = frames[lo];
  const next = frames[hi];
  const span = next.t - prev.t;
  const alpha = span > 1e-6 ? Math.max(0, Math.min(1, (t - prev.t) / span)) : 0;
  return { prev, next, alpha };
}

export const MIN_OCCLUSION_STATE_FRAMES = 8;
export const MIN_AIRBORNE_FRAMES = 5;
export const MAX_BRIDGED_GAP = 6;
export const PRESENCE_FADE_FRAMES = 6;
const AIRBORNE_Z = 0.04;

function bridgeShortGaps(states: boolean[], frames: number[], maxGap: number): boolean[] {
  const out = states.slice();
  let last = -1;
  for (let i = 0; i < states.length; i++) {
    if (!states[i]) continue;
    if (last >= 0 && i - last > 1 && frames[i] - frames[last] - 1 <= maxGap) out.fill(true, last + 1, i);
    last = i;
  }
  return out;
}

function absorbShortRuns(states: boolean[], minFrames: number, onlyTrue = false): boolean[] {
  const out = states.slice();
  let changed = true;
  while (changed) {
    changed = false;
    let start = 0;
    while (start < out.length) {
      let end = start;
      while (end + 1 < out.length && out[end + 1] === out[start]) end++;
      const bounded = start > 0 && end < out.length - 1;
      if (bounded && end - start + 1 < minFrames && (!onlyTrue || out[start])) {
        for (let i = start; i <= end; i++) out[i] = !out[i];
        changed = true;
      }
      start = end + 1;
    }
  }
  return out;
}

function smoothPresence(observed: boolean[], frames: number[], reach: number): number[] {
  return observed.map((_, i) => {
    let seen = 0;
    let total = 0;
    for (let j = Math.max(0, i - reach); j <= Math.min(observed.length - 1, i + reach); j++) {
      if (Math.abs(frames[j] - frames[i]) > reach) continue;
      total++;
      if (observed[j]) seen++;
    }
    return seen / total;
  });
}

export function debounceOcclusion(
  doc: FormationDocument,
  minFrames = MIN_OCCLUSION_STATE_FRAMES,
  minAirborneFrames = MIN_AIRBORNE_FRAMES,
): FormationDocument {
  const slots = new Map<number, { frame: number; dancer: number }[]>();
  doc.frames.forEach((frame, fi) =>
    frame.dancers.forEach((d, di) => {
      if (d.visible === false) return;
      const list = slots.get(d.track_id) ?? [];
      list.push({ frame: fi, dancer: di });
      slots.set(d.track_id, list);
    }),
  );

  const frames = doc.frames.map((f) => ({ ...f, dancers: f.dancers.slice() }));
  for (const list of slots.values()) {
    const source = list.map(({ frame, dancer }) => doc.frames[frame].dancers[dancer]);
    const seen = bridgeShortGaps(source.map((d) => !d.occluded), list.map((l) => l.frame), MAX_BRIDGED_GAP);
    const observed = absorbShortRuns(seen, minFrames, true);
    source.forEach((d, i) => {
      if (!d.confirmed || d.occluded || observed[i]) return;
      for (let j = i; j >= 0 && !source[j].occluded; j--) observed[j] = true;
      for (let j = i + 1; j < source.length && !source[j].occluded; j++) observed[j] = true;
    });
    const airborne = absorbShortRuns(
      absorbShortRuns(source.map((d) => (d.z ?? 0) > AIRBORNE_Z), minAirborneFrames, true),
      minAirborneFrames,
    );
    const presence = smoothPresence(observed, list.map((l) => l.frame), PRESENCE_FADE_FRAMES);
    list.forEach(({ frame, dancer }, i) => {
      const d = frames[frame].dancers[dancer];
      const z = d.z ?? 0;
      const grounded = !airborne[i] && z > AIRBORNE_Z;
      const lifted = airborne[i] && z <= AIRBORNE_Z;
      if (Boolean(d.occluded) === observed[i] || grounded || lifted || presence[i] !== Number(observed[i])) {
        frames[frame].dancers[dancer] = {
          ...d,
          occluded: !observed[i],
          presence: presence[i],
          ...(grounded ? { z: 0, is_airborne: false } : {}),
          ...(lifted ? { z: AIRBORNE_Z + 0.01, is_airborne: true } : {}),
        };
      }
    });
  }
  return { ...doc, frames };
}

function normalizeSingleObservation(d: DancerObservation): DancerObservation {
  const z = d.z ?? 0;
  return {
    ...d,
    z,
    is_airborne: z > 0.04,
    occluded: Boolean(d.occluded),
    visible: d.visible,
    partial: d.partial,
    anchor: d.anchor,
  };
}

function lerpAngle(a: number, b: number, t: number): number {
  const delta = Math.atan2(Math.sin(b - a), Math.cos(b - a));
  return a + delta * t;
}

export function interpolateDancersAtTime(
  doc: FormationDocument,
  t: number,
): DancerObservation[] {
  const { prev, next, alpha } = findBracketFrames(doc.frames, t);
  if (!prev) return [];
  if (!next || prev === next || alpha === 0) {
    return prev.dancers.filter((d) => d.visible !== false);
  }

  const nextByTrack = new Map<number, DancerObservation>();
  for (const d of next.dancers) {
    nextByTrack.set(d.track_id, d);
  }

  const prevTrackIds = new Set<number>();
  const result: DancerObservation[] = [];
  for (const a of prev.dancers) {
    prevTrackIds.add(a.track_id);
    const b = nextByTrack.get(a.track_id);
    const aVisible = a.visible !== false;
    const bVisible = b ? b.visible !== false : false;

    if (!aVisible) {
      if (b && bVisible && alpha >= 0.5) {
        result.push(normalizeSingleObservation(b));
      }
      continue;
    }

    if (!b) {
      result.push(normalizeSingleObservation(a));
      continue;
    }

    if (!bVisible) {
      if (alpha < 0.5) {
        result.push(normalizeSingleObservation(a));
      }
      continue;
    }

    const lerp = (u: number, v: number) => u + (v - u) * alpha;
    const z = lerp(a.z ?? 0, b.z ?? 0);
    result.push({
      ...a,
      x: lerp(a.x, b.x),
      y: lerp(a.y, b.y),
      z,
      is_airborne: z > 0.04,
      occluded: alpha < 0.5 ? Boolean(a.occluded) : Boolean(b.occluded),
      presence: lerp(a.presence ?? (a.occluded ? 0 : 1), b.presence ?? (b.occluded ? 0 : 1)),
      visible:
        a.visible !== undefined || b.visible !== undefined
          ? (a.visible ?? b.visible)
          : undefined,
      partial: alpha < 0.5 ? a.partial : b.partial,
      anchor: alpha < 0.5 ? a.anchor : b.anchor,
      heading: lerpAngle(a.heading, b.heading, alpha),
      bbox: [
        lerp(a.bbox[0], b.bbox[0]),
        lerp(a.bbox[1], b.bbox[1]),
        lerp(a.bbox[2], b.bbox[2]),
        lerp(a.bbox[3], b.bbox[3]),
      ],
      foot_uv: [lerp(a.foot_uv[0], b.foot_uv[0]), lerp(a.foot_uv[1], b.foot_uv[1])],
      keypoints:
        a.keypoints.length === b.keypoints.length
          ? a.keypoints.map((kp, i) => {
              const bKp = b.keypoints[i];
              if (kp[2] > 0.05 && bKp[2] > 0.05) {
                return [
                  lerp(kp[0], bKp[0]),
                  lerp(kp[1], bKp[1]),
                  lerp(kp[2], bKp[2]),
                ];
              }
              return alpha < 0.5
                ? [kp[0], kp[1], kp[2]]
                : [bKp[0], bKp[1], bKp[2]];
            })
          : a.keypoints,
      pose_3d:
        a.pose_3d &&
        b.pose_3d &&
        a.pose_3d.length === 17 &&
        b.pose_3d.length === 17
          ? a.pose_3d.map((p, i) => [
              lerp(p[0], b.pose_3d![i][0]),
              lerp(p[1], b.pose_3d![i][1]),
              lerp(p[2], b.pose_3d![i][2]),
            ])
          : alpha < 0.5
            ? a.pose_3d
            : b.pose_3d,
    });
  }

  if (alpha >= 0.5) {
    for (const b of next.dancers) {
      if (!prevTrackIds.has(b.track_id) && b.visible !== false) {
        result.push(normalizeSingleObservation(b));
      }
    }
  }

  return result;
}

export interface TrailSample {
  x: number;
  y: number;
  ageNorm: number;
}

export function collectTrailsByTrack(
  doc: FormationDocument,
  t: number,
  windowSec = 1.5,
): Map<number, TrailSample[]> {
  const trails = new Map<number, TrailSample[]>();
  const lastSeenT = new Map<number, number>();
  const frames = doc.frames;
  if (frames.length === 0) return trails;

  const startT = Math.max(0, t - windowSec);
  const { prev } = findBracketFrames(frames, startT);
  const startIdx = prev ? Math.max(0, frames.indexOf(prev)) : 0;

  for (let i = startIdx; i < frames.length; i++) {
    const f = frames[i];
    if (f.t > t) break;
    if (f.t < startT) continue;
    const ageNorm = 1 - Math.max(0, Math.min(1, (t - f.t) / windowSec));
    for (const d of f.dancers) {
      if (d.visible === false) {
        trails.delete(d.track_id);
        lastSeenT.delete(d.track_id);
        continue;
      }
      const prevT = lastSeenT.get(d.track_id);
      if (prevT !== undefined && f.t - prevT > 0.2) {
        trails.delete(d.track_id);
      }
      let arr = trails.get(d.track_id);
      if (!arr) {
        arr = [];
        trails.set(d.track_id, arr);
      }
      arr.push({ x: d.x, y: d.y, ageNorm });
      lastSeenT.set(d.track_id, f.t);
    }
  }

  for (const [trackId, prevT] of lastSeenT.entries()) {
    if (t - prevT > 0.2) {
      trails.delete(trackId);
    }
  }

  return trails;
}

export function collectTrackIds(doc: FormationDocument): number[] {
  const ids = new Set<number>();
  for (const frame of doc.frames) {
    for (const d of frame.dancers) {
      ids.add(d.track_id);
    }
  }
  return Array.from(ids).sort((a, b) => a - b);
}

export function applyTrackAssignment(
  doc: FormationDocument,
  trackId: number,
  memberId: string | null,
): FormationDocument {
  const nextMap = { ...doc.track_member_map };
  const key = String(trackId);
  if (memberId) {
    for (const [existingTrack, existingMember] of Object.entries(nextMap)) {
      if (existingMember === memberId && existingTrack !== key) {
        delete nextMap[existingTrack];
      }
    }
    nextMap[key] = memberId;
  } else {
    delete nextMap[key];
  }

  const nextFrames = doc.frames.map((frame) => ({
    ...frame,
    dancers: frame.dancers.map((d) => {
      if (d.track_id === trackId) {
        return { ...d, member_id: memberId };
      }
      if (memberId && d.member_id === memberId) {
        return { ...d, member_id: null };
      }
      return d;
    }),
  }));

  return {
    ...doc,
    track_member_map: nextMap,
    frames: nextFrames,
  };
}
