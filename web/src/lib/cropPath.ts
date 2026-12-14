import type { FormationDocument } from "@shared/schema/formation.ts";
import { resolveMemberId } from "./formationLookup";

const MARGIN = 0.08;
const COMFORT = 1.6;
const MIN_VIEW = 0.25;
const POSITION_SMOOTH_SEC = 0.4;
const ZOOM_SMOOTH_SEC = 1.5;

export interface CropPath {
  cx: Float32Array;
  cy: Float32Array;
  h: Float32Array;
  aspect: number;
}

export interface ViewRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface FollowTransform {
  k: number;
  tx: number;
  ty: number;
  fit: { x: number; y: number; w: number; h: number };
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

function smooth(values: Float32Array, radius: number): Float32Array {
  return boxSmooth(boxSmooth(values, radius), radius);
}

function dilate(values: Float32Array, radius: number, pick: (a: number, b: number) => number): Float32Array {
  const n = values.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = values[i];
    const lo = Math.max(0, i - radius);
    const hi = Math.min(n - 1, i + radius);
    for (let j = lo; j <= hi; j++) v = pick(v, values[j]);
    out[i] = v;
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

function containedCentre(
  target: Float32Array,
  low: Float32Array,
  high: Float32Array,
  half: Float32Array,
  extent: number,
  reach: number,
  radius: number,
): Float32Array {
  const floor = dilate(low.map((v, i) => Math.max(v, half[i])), reach, Math.max);
  const ceil = dilate(high.map((v, i) => Math.min(v, extent - half[i])), reach, Math.min);
  const clamped = target.map((v, i) =>
    floor[i] > ceil[i] ? (floor[i] + ceil[i]) / 2 : Math.min(Math.max(v, floor[i]), ceil[i]),
  );
  return smooth(clamped, radius);
}

export function buildCropPath(doc: FormationDocument, memberId: string): CropPath | null {
  const n = doc.frames.length;
  const fps = doc.video.fps || 30;
  const mediaW = doc.video.width || 1920;
  const mediaH = doc.video.height || 1080;
  const aspect = mediaW / mediaH;
  const x1 = new Float32Array(n);
  const y1 = new Float32Array(n);
  const x2 = new Float32Array(n);
  const y2 = new Float32Array(n);
  const known = new Uint8Array(n);
  doc.frames.forEach((frame, i) => {
    const d = frame.dancers.find(
      (x) => x.visible !== false && !x.occluded && resolveMemberId(x, doc.track_member_map) === memberId,
    );
    if (!d) return;
    [x1[i], y1[i], x2[i], y2[i]] = d.bbox;
    known[i] = 1;
  });
  if (!known.some(Boolean)) return null;
  for (const arr of [x1, y1, x2, y2]) fillGaps(arr, known);

  const rc = Math.max(1, Math.round(POSITION_SMOOTH_SEC * fps));
  const rh = Math.max(1, Math.round(ZOOM_SMOOTH_SEC * fps));
  const reach = 4 * rc;
  const ux1 = dilate(x1, reach, Math.min);
  const uy1 = dilate(y1, reach, Math.min);
  const ux2 = dilate(x2, reach, Math.max);
  const uy2 = dilate(y2, reach, Math.max);

  const wanted = ux1.map((_, i) => {
    const unionW = ux2[i] - ux1[i];
    const unionH = uy2[i] - uy1[i];
    const need = Math.max(unionH / (1 - 2 * MARGIN), unionW / (aspect - 2 * MARGIN));
    return Math.min(Math.max(need, unionH * COMFORT, mediaH * MIN_VIEW), mediaH);
  });
  const h = smooth(dilate(wanted, 2 * rh, Math.max), rh).map((v) => Math.min(v, mediaH));

  const margin = h.map((v) => v * MARGIN);
  const halfW = h.map((v) => (v * aspect) / 2);
  const halfH = h.map((v) => v / 2);
  const cx = containedCentre(
    smooth(x1.map((v, i) => (v + x2[i]) / 2), 2 * rc),
    x2.map((v, i) => v + margin[i] - halfW[i]),
    x1.map((v, i) => v - margin[i] + halfW[i]),
    halfW,
    mediaW,
    2 * rc,
    rc,
  );
  const cy = containedCentre(
    smooth(y1.map((v, i) => (v + y2[i]) / 2), 2 * rc),
    y2.map((v, i) => v + margin[i] - halfH[i]),
    y1.map((v, i) => v - margin[i] + halfH[i]),
    halfH,
    mediaH,
    2 * rc,
    rc,
  );
  return { cx, cy, h, aspect };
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

export function viewRect(path: CropPath, frame: number, mediaW: number, mediaH: number): ViewRect {
  const c = sampleAt(path, frame);
  const h = Math.min(c.h, mediaH);
  const w = Math.min(h * path.aspect, mediaW);
  return {
    x: Math.min(Math.max(c.cx - w / 2, 0), mediaW - w),
    y: Math.min(Math.max(c.cy - h / 2, 0), mediaH - h),
    w,
    h,
  };
}

export function followTransform(
  view: ViewRect,
  mediaW: number,
  mediaH: number,
  fit: FollowTransform["fit"],
  mirror: boolean,
): FollowTransform {
  const k = mediaH / view.h;
  const fx = (mirror ? mediaW - (view.x + view.w) : view.x) / mediaW;
  const fy = view.y / mediaH;
  const tx = fit.x - k * (fit.x + fx * fit.w);
  const ty = fit.y - k * (fit.y + fy * fit.h);
  return {
    k,
    tx,
    ty,
    fit: { x: k * fit.x + tx, y: k * fit.y + ty, w: k * fit.w, h: k * fit.h },
  };
}
