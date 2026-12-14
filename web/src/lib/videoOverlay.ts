import {
  COCO_SKELETON_EDGES,
  type DancerObservation,
  type FormationDocument,
  type Member,
} from "@shared/schema/formation.ts";
import { resolveMemberId } from "./formationLookup";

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
}

const FALLBACK_COLOR = "#94a3b8";
const LABEL_FONT = "500 11px Inter, Hiragino Sans, Noto Sans JP, sans-serif";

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
    if (dancer.visible === false || dancer.occluded) continue;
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

export function drawOverlay(
  ctx: CanvasRenderingContext2D,
  geometry: OverlayGeometry,
  state: OverlayState,
): void {
  const { doc, dancers, memberById, focusMemberId, selectedTrackId } = state;
  const { fit } = geometry;
  const map = makeMapper(geometry);

  for (const dancer of dancers) {
    if (dancer.visible === false || dancer.occluded) continue;
    const memberId = resolveMemberId(dancer, doc.track_member_map);
    const member = memberId ? memberById.get(memberId) : undefined;
    const color = member?.color ?? FALLBACK_COLOR;
    const isFocused = focusMemberId !== null && memberId === focusMemberId;
    const isDimmed = focusMemberId !== null && !isFocused;
    const isSelected = selectedTrackId === dancer.track_id;

    ctx.save();
    ctx.globalAlpha = isDimmed ? 0.18 : isFocused ? 1 : 0.9;

    if (dancer.keypoints.length >= 17) {
      ctx.strokeStyle = color;
      ctx.lineWidth = isFocused ? 2.6 : 1.7;
      ctx.lineCap = "round";
      for (const [aIdx, bIdx] of COCO_SKELETON_EDGES) {
        const kpA = dancer.keypoints[aIdx];
        const kpB = dancer.keypoints[bIdx];
        if (!kpA || !kpB || kpA[2] < 0.3 || kpB[2] < 0.3) continue;
        ctx.beginPath();
        ctx.moveTo(map.x(kpA[0]), map.y(kpA[1]));
        ctx.lineTo(map.x(kpB[0]), map.y(kpB[1]));
        ctx.stroke();
      }
      ctx.fillStyle = color;
      for (const kp of dancer.keypoints) {
        if (kp[2] < 0.3) continue;
        ctx.beginPath();
        ctx.arc(map.x(kp[0]), map.y(kp[1]), isFocused ? 3 : 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const fx = map.x(dancer.foot_uv[0]);
    const fy = map.y(dancer.foot_uv[1]);
    ctx.beginPath();
    ctx.arc(fx, fy, isSelected || isFocused ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    if (isSelected) {
      ctx.strokeStyle = "#ececef";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    if (dancer.partial === true) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([2.5, 2.5]);
      ctx.beginPath();
      ctx.arc(fx, fy, isSelected || isFocused ? 9 : 7.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(fx - 10, fy);
      ctx.lineTo(fx - 6, fy);
      ctx.moveTo(fx + 6, fy);
      ctx.lineTo(fx + 10, fy);
      ctx.stroke();
      if (dancer.anchor) {
        ctx.font = "500 9px Inter, Hiragino Sans, Noto Sans JP, sans-serif";
        const anchorW = ctx.measureText(dancer.anchor).width + 8;
        ctx.fillStyle = "rgba(15, 15, 16, 0.75)";
        ctx.beginPath();
        ctx.roundRect(fx - anchorW / 2, fy + 10, anchorW, 13, 3);
        ctx.fill();
        ctx.fillStyle = "rgba(236, 236, 239, 0.85)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(dancer.anchor, fx, fy + 16.5);
      }
    }

    const [x1, y1, x2] = dancer.bbox;
    const bx = geometry.mirror ? map.x(x2) : map.x(x1);
    const bw = Math.abs(map.x(x2) - map.x(x1));
    const by = map.y(y1);

    const label = member ? member.short_name : `#${dancer.track_id}`;
    ctx.font = LABEL_FONT;
    const pillW = ctx.measureText(label).width + 12;
    const pillH = 18;
    const pillX = bx + bw / 2 - pillW / 2;
    const pillY = Math.max(fit.y + 4, by - pillH - 4);

    ctx.fillStyle = "rgba(15, 15, 16, 0.78)";
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, pillH, 9);
    ctx.fill();
    if (isSelected) {
      ctx.strokeStyle = "#ececef";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, pillX + pillW / 2, pillY + pillH / 2 + 0.5);
    ctx.restore();
  }
}
