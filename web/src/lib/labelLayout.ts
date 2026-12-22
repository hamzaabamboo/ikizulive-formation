import type { Keypoint } from "@shared/schema/formation.ts";

export interface LabelBox {
  id: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface LabelBounds {
  left: number;
  top: number;
  right: number;
}

export interface MarkerBounds extends LabelBounds {
  bottom: number;
}

export interface LabelLayout {
  lift: Map<number, number>;
  settled: boolean;
  time: number;
}

export interface MarkerLabel {
  id: number;
  x: number;
  y: number;
  radius: number;
  w: number;
  h: number;
}

export interface MarkerLabelLayout {
  side: Map<number, number>;
  offset: Map<number, [number, number]>;
  settled: boolean;
  time: number;
}

const GAP = 2;
const EASE_SEC = 0.12;
const RESET_SEC = 0.5;
const SIDES: ReadonlyArray<{ dx: number; dy: number; cost: number }> = [
  { dx: 0, dy: -1, cost: 0 },
  { dx: 0, dy: 1, cost: 6 },
  { dx: 1, dy: 0, cost: 10 },
  { dx: -1, dy: 0, cost: 10 },
];
const SWITCH_COST = 40;

export function createLabelLayout(): LabelLayout {
  return { lift: new Map(), settled: true, time: -Infinity };
}

export function createMarkerLabelLayout(): MarkerLabelLayout {
  return { side: new Map(), offset: new Map(), settled: true, time: -Infinity };
}

export function headCenter(keypoints: Keypoint[]): [number, number] {
  let x = 0;
  let y = 0;
  for (let i = 0; i < 5; i++) {
    x += keypoints[i][0] / 5;
    y += keypoints[i][1] / 5;
  }
  return [x, y];
}

export function headAnchor(keypoints: Keypoint[]): [number, number] {
  const [x, y] = headCenter(keypoints);
  const hipY = (keypoints[11][1] + keypoints[12][1]) / 2;
  const shoulderY = (keypoints[5][1] + keypoints[6][1]) / 2;
  return [x, y - Math.max(10, 0.42 * Math.abs(hipY - shoulderY))];
}

function easeSince(layout: { time: number }, now: number): number {
  const elapsed = now - layout.time;
  layout.time = now;
  return elapsed > RESET_SEC ? 1 : 1 - Math.exp(-Math.max(0, elapsed) / EASE_SEC);
}

function targetLifts(boxes: LabelBox[], current: Map<number, number>): Map<number, number> {
  const lifts = new Map<number, number>();
  const placed: LabelBox[] = [];
  const order = [...boxes].sort((a, b) => b.y - (current.get(b.id) ?? 0) * 0.5 - (a.y - (current.get(a.id) ?? 0) * 0.5) || a.id - b.id);
  for (const box of order) {
    let y = box.y;
    for (let moved = true; moved; ) {
      moved = false;
      for (const other of placed) {
        const apart = Math.abs(box.x - other.x) >= (box.w + other.w) / 2 + GAP;
        if (apart || y - box.h >= other.y + GAP || y + GAP <= other.y - other.h) continue;
        y = other.y - other.h - GAP;
        moved = true;
      }
    }
    placed.push({ ...box, y });
    lifts.set(box.id, box.y - y);
  }
  return lifts;
}

export function layoutLabels(
  layout: LabelLayout,
  boxes: LabelBox[],
  bounds: LabelBounds,
  now = performance.now() / 1000,
): Map<number, { x: number; y: number }> {
  const ease = easeSince(layout, now);
  const clamped = boxes.map((b) => ({
    ...b,
    x: Math.max(bounds.left + b.w / 2, Math.min(bounds.right - b.w / 2, b.x)),
    y: Math.max(bounds.top + b.h, b.y),
  }));
  const targets = targetLifts(clamped, layout.lift);
  const result = new Map<number, { x: number; y: number }>();
  const lifts = new Map<number, number>();
  layout.settled = true;
  for (const box of clamped) {
    const target = targets.get(box.id) ?? 0;
    const before = layout.lift.get(box.id) ?? target;
    const lift = before + (target - before) * ease;
    if (Math.abs(target - lift) > 0.5) layout.settled = false;
    lifts.set(box.id, lift);
    result.set(box.id, { x: box.x, y: Math.max(bounds.top + box.h, box.y - lift) });
  }
  layout.lift = lifts;
  return result;
}

function overlapArea(ax: number, ay: number, aw: number, ah: number, bx: number, by: number, bw: number, bh: number): number {
  const w = (aw + bw) / 2 + GAP - Math.abs(ax - bx);
  const h = (ah + bh) / 2 + GAP - Math.abs(ay - by);
  return w > 0 && h > 0 ? w * h : 0;
}

export function layoutMarkerLabels(
  layout: MarkerLabelLayout,
  labels: MarkerLabel[],
  markers: MarkerLabel[],
  bounds: MarkerBounds,
  now = performance.now() / 1000,
): Map<number, { x: number; y: number }> {
  const ease = easeSince(layout, now);
  const placed: Array<{ x: number; y: number; w: number; h: number }> = [];
  const result = new Map<number, { x: number; y: number }>();
  const side = new Map<number, number>();
  const offset = new Map<number, [number, number]>();
  layout.settled = true;
  for (const label of labels) {
    const previous = layout.side.get(label.id);
    let best = 0;
    let bestCost = Infinity;
    let bestOffset: [number, number] = [0, 0];
    SIDES.forEach(({ dx, dy, cost }, index) => {
      const ox = dx * (label.radius + GAP + label.w / 2);
      const oy = dy * (label.radius + GAP + label.h / 2);
      const x = label.x + ox;
      const y = label.y + oy;
      let total = cost + (previous === undefined || previous === index ? 0 : SWITCH_COST);
      const outX = Math.max(0, bounds.left + label.w / 2 - x, x + label.w / 2 - bounds.right);
      const outY = Math.max(0, bounds.top + label.h / 2 - y, y + label.h / 2 - bounds.bottom);
      total += 3 * (outX * label.h + outY * label.w);
      for (const p of placed) total += 2 * overlapArea(x, y, label.w, label.h, p.x, p.y, p.w, p.h);
      for (const m of markers) {
        if (m.id !== label.id) total += overlapArea(x, y, label.w, label.h, m.x, m.y, m.radius * 2, m.radius * 2);
      }
      if (total < bestCost) {
        best = index;
        bestCost = total;
        bestOffset = [ox, oy];
      }
    });
    const from = layout.offset.get(label.id) ?? bestOffset;
    const eased: [number, number] = [
      from[0] + (bestOffset[0] - from[0]) * ease,
      from[1] + (bestOffset[1] - from[1]) * ease,
    ];
    if (Math.hypot(bestOffset[0] - eased[0], bestOffset[1] - eased[1]) > 0.5) layout.settled = false;
    side.set(label.id, best);
    offset.set(label.id, eased);
    placed.push({ x: label.x + bestOffset[0], y: label.y + bestOffset[1], w: label.w, h: label.h });
    result.set(label.id, { x: label.x + eased[0], y: label.y + eased[1] });
  }
  layout.side = side;
  layout.offset = offset;
  return result;
}
