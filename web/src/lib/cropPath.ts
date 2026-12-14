import type { FormationDocument } from "@shared/schema/formation.ts";
import { resolveMemberId } from "./formationLookup";

export const CROP_ASPECT = 360 / 640;
const PAD = 0.35;
const SMOOTH_FRAMES = 45;

export interface CropPath {
  cx: Float32Array;
  cy: Float32Array;
  h: Float32Array;
}

function boxSmooth(values: Float32Array, radius: number): Float32Array {
  const n = values.length;
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + values[i];
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - radius);
    const hi = Math.min(n, i + radius + 1);
    out[i] = (prefix[hi] - prefix[lo]) / (hi - lo);
  }
  return out;
}

function fillGaps(values: Float32Array, known: Uint8Array): void {
  let last = -1;
  for (let i = 0; i < values.length; i++) {
    if (!known[i]) continue;
    if (last === -1) values.fill(values[i], 0, i);
    else
      for (let j = last + 1; j < i; j++)
        values[j] = values[last] + ((values[i] - values[last]) * (j - last)) / (i - last);
    last = i;
  }
  if (last >= 0) values.fill(values[last], last + 1);
}

function smooth(values: Float32Array): Float32Array {
  return boxSmooth(boxSmooth(values, SMOOTH_FRAMES), SMOOTH_FRAMES);
}

export function buildCropPath(doc: FormationDocument, memberId: string): CropPath | null {
  const n = doc.frames.length;
  const cx = new Float32Array(n);
  const foot = new Float32Array(n);
  const h = new Float32Array(n);
  const known = new Uint8Array(n);
  doc.frames.forEach((frame, i) => {
    const d = frame.dancers.find(
      (x) => x.visible !== false && !x.occluded && resolveMemberId(x, doc.track_member_map) === memberId,
    );
    if (!d) return;
    const [x1, y1, x2, y2] = d.bbox;
    cx[i] = (x1 + x2) / 2;
    foot[i] = y2;
    h[i] = Math.max(y2 - y1, (x2 - x1) * (1 / CROP_ASPECT)) * (1 + PAD * 2);
    known[i] = 1;
  });
  if (!known.some(Boolean)) return null;
  for (const arr of [cx, foot, h]) fillGaps(arr, known);
  const sh = smooth(h);
  const sfoot = smooth(foot);
  return { cx: smooth(cx), cy: sfoot.map((f, i) => f - sh[i] * 0.4), h: sh };
}

export function sampleAt(path: CropPath, frame: number) {
  const n = path.cx.length;
  const f = Math.min(Math.max(frame, 0), n - 1);
  const i = Math.floor(f);
  const j = Math.min(i + 1, n - 1);
  const t = f - i;
  const mix = (a: Float32Array) => a[i] + (a[j] - a[i]) * t;
  return { cx: mix(path.cx), cy: mix(path.cy), h: mix(path.h) };
}

