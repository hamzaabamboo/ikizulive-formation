import {
  COCO_SKELETON_EDGES,
  type DancerObservation,
  type FormationDocument,
  type Member,
} from "@shared/schema/formation.ts";
import { resolveMemberId } from "./formationLookup";
import { type LabelLayout, headAnchor, headCenter, layoutLabels } from "./labelLayout";
import { font, token, withAlpha } from "./theme";

const OBSERVED_JOINT = 0.4;
const DRAWN_JOINT = 0.3;
const ESTIMATED_ALPHA = 0.42;
const LABEL_SIZES = { regular: { font: 12, height: 18, pad: 12 }, compact: { font: 10, height: 12, pad: 4 } };
const COMPACT_WIDTH = 480;
const BODY_EDGES = COCO_SKELETON_EDGES.filter(([a, b]) => a >= 5 && b >= 5);
const BODY_START = 5;

export interface ContainRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface OverlayGeometry {
  fit: ContainRect;
  mediaW: number;
  mediaH: number;
  mirror: boolean;
}

export interface OverlayState {
  doc: FormationDocument;
  dancers: DancerObservation[];
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  labels: LabelLayout;
}

export function computeContainRect(
  boxW: number,
  boxH: number,
  mediaW: number,
  mediaH: number,
): ContainRect {
  if (boxW <= 0 || boxH <= 0 || mediaW <= 0 || mediaH <= 0) {
    return { x: 0, y: 0, w: boxW, h: boxH };
  }
  const scale = Math.min(boxW / mediaW, boxH / mediaH);
  const w = mediaW * scale;
  const h = mediaH * scale;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
}

export function makeMapper({ fit, mediaW, mediaH, mirror }: OverlayGeometry) {
  return {
    x: (px: number) =>
      mirror ? fit.x + fit.w - (px / mediaW) * fit.w : fit.x + (px / mediaW) * fit.w,
    y: (py: number) => fit.y + (py / mediaH) * fit.h,
  };
}

export function pickTrack(
  geometry: OverlayGeometry,
  dancers: DancerObservation[],
  clickX: number,
  clickY: number,
): number | null {
  const map = makeMapper(geometry);
  let closestTrack: number | null = null;
  let closestDist = 42;
  for (const dancer of dancers) {
    if (dancer.visible === false) continue;
    const cx = (map.x(dancer.bbox[0]) + map.x(dancer.bbox[2])) / 2;
    const cy = (map.y(dancer.bbox[1]) + map.y(dancer.bbox[3])) / 2;
    const dist = Math.hypot(clickX - cx, clickY - cy);
    if (dist < closestDist) {
      closestDist = dist;
      closestTrack = dancer.track_id;
    }
  }
  return closestTrack;
}

function presenceOf(dancer: DancerObservation): number {
  return dancer.presence ?? (dancer.occluded ? 0 : 1);
}

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  map: ReturnType<typeof makeMapper>,
  dancer: DancerObservation,
  color: string,
  alpha: number,
  width: number,
): void {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  for (const [aIdx, bIdx] of BODY_EDGES) {
    const a = dancer.keypoints[aIdx];
    const b = dancer.keypoints[bIdx];
    if (!a || !b || a[2] < DRAWN_JOINT || b[2] < DRAWN_JOINT) continue;
    ctx.globalAlpha = a[2] < OBSERVED_JOINT || b[2] < OBSERVED_JOINT ? alpha * 0.6 : alpha;
    ctx.beginPath();
    ctx.moveTo(map.x(a[0]), map.y(a[1]));
    ctx.lineTo(map.x(b[0]), map.y(b[1]));
    ctx.stroke();
  }
  const [headX, headY] = headCenter(dancer.keypoints);
  const [leftShoulder, rightShoulder] = [dancer.keypoints[5], dancer.keypoints[6]];
  ctx.globalAlpha = Math.max(leftShoulder[2], rightShoulder[2]) < OBSERVED_JOINT ? alpha * 0.6 : alpha;
  ctx.beginPath();
  ctx.moveTo(map.x((leftShoulder[0] + rightShoulder[0]) / 2), map.y((leftShoulder[1] + rightShoulder[1]) / 2));
  ctx.lineTo(map.x(headX), map.y(headY));
  ctx.stroke();
  for (const [x, y, conf] of dancer.keypoints.slice(BODY_START)) {
    if (conf < OBSERVED_JOINT) continue;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(map.x(x), map.y(y), width * 1.15, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function drawOverlay(
  ctx: CanvasRenderingContext2D,
  geometry: OverlayGeometry,
  state: OverlayState,
): void {
  const { doc, memberById, focusMemberId, selectedTrackId } = state;
  const { fit } = geometry;
  const map = makeMapper(geometry);
  const size = fit.w < COMPACT_WIDTH ? LABEL_SIZES.compact : LABEL_SIZES.regular;
  ctx.font = font(500, size.font);
  const people = state.dancers
    .filter((d) => d.visible !== false && d.keypoints.length >= 17)
    .map((dancer) => {
      const memberId = resolveMemberId(dancer, doc.track_member_map);
      const member = memberId ? memberById.get(memberId) : undefined;
      const focused = focusMemberId !== null && memberId === focusMemberId;
      const dimmed = focusMemberId !== null && !focused;
      const presence = presenceOf(dancer);
      const strength = ESTIMATED_ALPHA + (0.92 - ESTIMATED_ALPHA) * presence;
      const text = member ? member.short_name : `#${dancer.track_id}`;
      const anchor = headAnchor(dancer.keypoints);
      return {
        dancer,
        text,
        focused,
        labelled: !dimmed || selectedTrackId === dancer.track_id,
        selected: selectedTrackId === dancer.track_id,
        color: member?.color ?? token("--color-mute"),
        alpha: dimmed ? 0.18 * strength : focused ? Math.max(strength, 0.7) : strength,
        anchorX: map.x(anchor[0]),
        anchorY: map.y(anchor[1]),
        width: ctx.measureText(text).width + size.pad,
      };
    })
    .sort((a, b) => a.dancer.foot_uv[1] - b.dancer.foot_uv[1]);

  for (const p of people) {
    ctx.save();
    drawSkeleton(ctx, map, p.dancer, p.color, p.alpha, p.focused ? 2.6 : 1.7);
    ctx.globalAlpha = p.alpha;
    const fx = map.x(p.dancer.foot_uv[0]);
    const fy = map.y(p.dancer.foot_uv[1]);
    ctx.beginPath();
    ctx.arc(fx, fy, p.selected || p.focused ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fillStyle = p.color;
    ctx.fill();
    if (p.selected) {
      ctx.strokeStyle = token("--color-fg");
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();
  }

  const labelled = people.filter((p) => p.labelled);
  const placed = layoutLabels(
    state.labels,
    labelled.map((p) => ({ id: p.dancer.track_id, x: p.anchorX, y: p.anchorY, w: p.width, h: size.height })),
    { left: fit.x + 4, top: fit.y + 4, right: fit.x + fit.w - 4 },
  );
  for (const p of labelled) {
    const spot = placed.get(p.dancer.track_id);
    if (!spot) continue;
    const top = spot.y - size.height;
    ctx.save();
    ctx.globalAlpha = p.alpha;
    if (p.anchorY - spot.y > 6) {
      ctx.strokeStyle = p.color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(spot.x, spot.y);
      ctx.lineTo(p.anchorX, p.anchorY);
      ctx.stroke();
    }
    ctx.fillStyle = withAlpha(token("--color-ink"), 0.78);
    ctx.beginPath();
    ctx.roundRect(spot.x - p.width / 2, top, p.width, size.height, size.height / 2);
    ctx.fill();
    if (p.selected) {
      ctx.strokeStyle = token("--color-fg");
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
    ctx.globalAlpha = Math.max(p.alpha, 0.75);
    ctx.fillStyle = p.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(p.text, spot.x, top + size.height / 2 + 0.5);
    ctx.restore();
  }
}
