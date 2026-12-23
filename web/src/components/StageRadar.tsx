import { useEffect, useRef } from "react";
import type {
  DancerObservation,
  FormationDocument,
  Member,
} from "@shared/schema/formation.ts";
import {
  resolveMemberId,
  type StageBounds,
  type TrailSample,
} from "../lib/formationLookup";
import { createMarkerLabelLayout, layoutMarkerLabels, type MarkerLabel } from "../lib/labelLayout";
import { trackKeyAction } from "../lib/trackCycle";
import { font, token, withAlpha } from "../lib/theme";

interface StageRadarProps {
  doc: FormationDocument;
  stageBounds: StageBounds;
  dancers: DancerObservation[];
  trailsByTrack: Map<number, TrailSample[]>;
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  loading: boolean;
  onSelectTrack: (trackId: number | null) => void;
  className?: string;
}

interface HitNode {
  trackId: number;
  px: number;
  py: number;
}

interface RadarLabel extends MarkerLabel {
  text: string;
  color: string;
}

const NO_DANCERS: DancerObservation[] = [];
const LABEL_HEIGHT = 14;

export function StageRadar({
  doc,
  stageBounds,
  dancers: observedDancers,
  trailsByTrack,
  memberById,
  focusMemberId,
  selectedTrackId,
  mirror,
  loading,
  onSelectTrack,
  className = "",
}: StageRadarProps) {
  const dancers = loading ? NO_DANCERS : observedDancers;
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitNodesRef = useRef<HitNode[]>([]);
  const labelsRef = useRef(createMarkerLabelLayout());

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;
    let raf = 0;

    const draw = () => {
      cancelAnimationFrame(raf);
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      const widthM = doc.stage.width_m || 10;
      const depthM = doc.stage.depth_m || 6;
      const stepM = doc.stage.numbering_step_m || 1;

      const padX = 14;
      const padTop = 28;
      const padBottom = 42;
      const availW = Math.max(120, rect.width - padX * 2);
      const availH = Math.max(100, rect.height - padTop - padBottom);

      const scale = Math.min(availW / widthM, availH / depthM);
      const stageW = widthM * scale;
      const stageH = depthM * scale;
      const originX = (rect.width - stageW) / 2;
      const originY = padTop + (availH - stageH) / 2;

      const toCanvasX = (x: number) => {
        const effectiveX = mirror ? -x : x;
        return originX + ((effectiveX + widthM / 2) / widthM) * stageW;
      };
      const toCanvasY = (y: number) => {
        const span = Math.max(0.1, stageBounds.maxY - stageBounds.minY);
        const norm = (y - stageBounds.minY) / span;
        return originY + (1 - norm) * stageH;
      };

      const centerX = originX + stageW / 2;
      const stepPx = stepM * scale;
      const strokeLine = (x1: number, y1: number, x2: number, y2: number, alpha: number) => {
        ctx.strokeStyle = withAlpha(token("--color-fg"), alpha);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      };
      const axisY = rect.height - 34;

      ctx.fillStyle = token("--color-floor");
      ctx.fillRect(0, 0, rect.width, rect.height);
      ctx.lineWidth = 1;

      const firstRow = -Math.floor(originY / stepPx);
      const lastRow = Math.floor((axisY - originY) / stepPx);
      const depthSteps = Math.round(depthM / stepM);
      for (let row = firstRow; row <= lastRow; row++) {
        const gy = originY + row * stepPx;
        strokeLine(0, gy, rect.width, gy, row === 0 || row === depthSteps ? 0.16 : 0.06);
      }

      const columns = Math.floor(rect.width / 2 / stepPx);
      const edgeColumn = Math.round(widthM / 2 / stepM);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let column = -columns; column <= columns; column++) {
        const gx = centerX + column * stepPx;
        const isCenter = column === 0;
        if (isCenter) ctx.setLineDash([4, 4]);
        strokeLine(gx, 0, gx, axisY, isCenter ? 0.24 : Math.abs(column) === edgeColumn ? 0.16 : 0.08);
        ctx.setLineDash([]);

        const numLabel = String(Math.abs(column) * stepM);
        ctx.font = isCenter ? font(700, 12) : font(500, 11);
        if (gx - 8 < 0 || gx + 8 > rect.width) continue;
        ctx.fillStyle = isCenter ? token("--color-fg") : token("--color-mute");
        ctx.fillText(numLabel, gx, axisY + 4);
      }

      ctx.font = font(500, 11);
      ctx.fillStyle = token("--color-mute");
      ctx.fillText("Front / camera", centerX, axisY + 19);
      ctx.lineWidth = 4;
      ctx.lineJoin = "round";
      ctx.strokeStyle = token("--color-floor");
      ctx.strokeText("Back", centerX, 8);
      ctx.fillText("Back", centerX, 8);

      for (const dancer of dancers) {
        if (dancer.visible === false) continue;
        const trail = trailsByTrack.get(dancer.track_id);
        if (!trail || trail.length < 2) continue;

        const memberId = resolveMemberId(dancer, doc.track_member_map);
        const member = memberId ? memberById.get(memberId) : undefined;
        const color = member?.color ?? token("--color-mute");
        const isFocused = focusMemberId !== null && memberId === focusMemberId;
        const isDimmed = focusMemberId !== null && !isFocused;

        for (let i = 1; i < trail.length; i++) {
          const prev = trail[i - 1];
          const curr = trail[i];
          const baseAlpha = isDimmed ? 0.09 : isFocused ? 0.82 : 0.48;
          const segAlpha = Math.max(0.03, curr.ageNorm * baseAlpha);
          ctx.beginPath();
          ctx.moveTo(toCanvasX(prev.x), toCanvasY(prev.y));
          ctx.lineTo(toCanvasX(curr.x), toCanvasY(curr.y));
          ctx.strokeStyle = withAlpha(color, segAlpha);
          ctx.lineWidth = isFocused ? 3.2 : 2.2;
          ctx.lineCap = "round";
          ctx.stroke();
        }
      }

      const hitNodes: HitNode[] = [];
      const labels: RadarLabel[] = [];
      const markers: MarkerLabel[] = [];

      const sortedDancers = dancers
        .filter((d) => d.visible !== false)
        .sort((a, b) => {
        const aFocus =
          focusMemberId !== null &&
          resolveMemberId(a, doc.track_member_map) === focusMemberId;
        const bFocus =
          focusMemberId !== null &&
          resolveMemberId(b, doc.track_member_map) === focusMemberId;
        if (aFocus !== bFocus) return aFocus ? 1 : -1;
        if ((a.track_id === selectedTrackId) !== (b.track_id === selectedTrackId)) {
          return a.track_id === selectedTrackId ? 1 : -1;
        }
        return a.track_id - b.track_id;
      });

      for (const dancer of sortedDancers) {
        const px = toCanvasX(dancer.x);
        const py = toCanvasY(dancer.y);
        hitNodes.push({ trackId: dancer.track_id, px, py });

        const memberId = resolveMemberId(dancer, doc.track_member_map);
        const member = memberId ? memberById.get(memberId) : undefined;
        const color = member?.color ?? token("--color-mute");
        const isFocused = focusMemberId !== null && memberId === focusMemberId;
        const isDimmed = focusMemberId !== null && !isFocused;
        const isSelected = selectedTrackId === dancer.track_id;
        const jumpZ = dancer.z ?? 0;
        const isAirborne = jumpZ > 0.05;
        const jumpScale = isAirborne ? Math.min(1, jumpZ / 0.45) : 0;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.2 : 1;

        const radius = (isFocused ? 11.5 : 9.5) + jumpScale * 2.8;

        if (isAirborne) {
          ctx.beginPath();
          ctx.arc(px, py, radius + 4.5 + jumpScale * 2, 0, Math.PI * 2);
          ctx.strokeStyle = withAlpha(color, 0.72);
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        if (isSelected) {
          ctx.beginPath();
          ctx.arc(px, py, radius + 6.5, 0, Math.PI * 2);
          ctx.strokeStyle = token("--color-fg");
          ctx.lineWidth = 2;
          ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        const numText = member ? String(member.number) : String(dancer.track_id);
        ctx.font = font(700, 10);
        ctx.fillStyle = token("--color-ink");
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(numText, px, py + 0.5);

        ctx.restore();

        const text = member ? member.short_name : `#${dancer.track_id}`;
        ctx.font = font(600, 12);
        const marker = {
          id: dancer.track_id,
          x: px,
          y: py,
          radius: isSelected ? radius + 7.5 : radius,
          w: ctx.measureText(text).width,
          h: LABEL_HEIGHT,
        };
        markers.push(marker);
        if (!isDimmed || isSelected) {
          labels.push({ ...marker, text, color: isSelected ? token("--color-fg") : color });
        }
      }

      const spots = layoutMarkerLabels(labelsRef.current, labels, markers, {
        left: 2,
        top: 24,
        right: rect.width - 2,
        bottom: axisY,
      });
      ctx.font = font(600, 12);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      ctx.lineWidth = 4;
      ctx.strokeStyle = token("--color-floor");
      for (const label of labels) {
        const spot = spots.get(label.id);
        if (spot) ctx.strokeText(label.text, spot.x, spot.y);
      }
      for (const label of labels) {
        const spot = spots.get(label.id);
        if (!spot) continue;
        ctx.fillStyle = label.color;
        ctx.fillText(label.text, spot.x, spot.y);
      }
      if (!labelsRef.current.settled) raf = requestAnimationFrame(draw);

      hitNodesRef.current = hitNodes;
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, [
    dancers,
    doc,
    focusMemberId,
    memberById,
    mirror,
    selectedTrackId,
    stageBounds,
    trailsByTrack,
  ]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    let closestTrack: number | null = null;
    let closestDist = 26;
    for (const node of hitNodesRef.current) {
      const dist = Math.hypot(x - node.px, y - node.py);
      if (dist < closestDist) {
        closestDist = dist;
        closestTrack = node.trackId;
      }
    }
    onSelectTrack(closestTrack);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    const action = trackKeyAction(e.key, dancers, selectedTrackId, mirror);
    if (!action.handled) return;
    e.preventDefault();
    onSelectTrack(action.trackId ?? null);
  };

  const hasDancers = dancers.some((d) => d.visible !== false);

  return (
    <section className={`flex min-h-0 flex-col ${className}`}>
      <div ref={containerRef} className="stage-frame relative min-h-0 flex-1 overflow-hidden rounded-lg border border-line bg-floor">
        <canvas
          ref={canvasRef}
          onClick={handleClick}
          onKeyDown={handleKeyDown}
          tabIndex={0}
          role="group"
          aria-label="Formation view. Left and right arrows pick a dancer, Escape clears."
          className="h-full w-full cursor-pointer -outline-offset-2"
        />
        {!hasDancers && (
          <p role="status" className="pointer-events-none absolute inset-x-6 top-1/2 -translate-y-1/2 text-center text-sm text-soft">
            {loading
              ? "Loading formation data"
              : "No dancers tracked at this moment. Seek to a part of the song with tracked dancers, or load a formation .json from the Files menu."}
          </p>
        )}
      </div>
    </section>
  );
}
