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

interface StageRadarProps {
  doc: FormationDocument;
  stageBounds: StageBounds;
  dancers: DancerObservation[];
  trailsByTrack: Map<number, TrailSample[]>;
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  onSelectTrack: (trackId: number | null) => void;
  className?: string;
}

interface HitNode {
  trackId: number;
  px: number;
  py: number;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return `rgba(148, 163, 184, ${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function StageRadar({
  doc,
  stageBounds,
  dancers,
  trailsByTrack,
  memberById,
  focusMemberId,
  selectedTrackId,
  mirror,
  onSelectTrack,
  className = "",
}: StageRadarProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitNodesRef = useRef<HitNode[]>([]);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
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

      const padX = 28;
      const padTop = 36;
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

      ctx.fillStyle = "#1b1b1f";
      ctx.strokeStyle = "#2a2a2e";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(originX, originY, stageW, stageH, 8);
      ctx.fill();
      ctx.stroke();

      const halfW = widthM / 2;
      const maxMark = Math.floor(halfW - 0.001);
      for (let m = -maxMark; m <= maxMark; m += stepM) {
        const gx = toCanvasX(m);
        const isCenter = Math.abs(m) < 0.001;
        ctx.beginPath();
        ctx.moveTo(gx, originY);
        ctx.lineTo(gx, originY + stageH);
        ctx.strokeStyle = isCenter
          ? "rgba(236, 236, 239, 0.24)"
          : "rgba(236, 236, 239, 0.06)";
        ctx.lineWidth = isCenter ? 1.25 : 1;
        if (isCenter) ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        const numLabel = String(Math.abs(Math.round(m)));
        ctx.font = isCenter
          ? "700 11px Inter, sans-serif"
          : "500 10px Inter, sans-serif";
        ctx.fillStyle = isCenter ? "#ececef" : "#8b8b93";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(numLabel, gx, originY + stageH + 6);
        ctx.textBaseline = "bottom";
        ctx.fillText(numLabel, gx, originY - 5);
      }

      const depthSteps = Math.floor(depthM / stepM);
      for (let d = 1; d < depthSteps; d++) {
        const gy = originY + (d / depthM) * stageH;
        ctx.beginPath();
        ctx.moveTo(originX, gy);
        ctx.lineTo(originX + stageW, gy);
        ctx.strokeStyle = "rgba(236, 236, 239, 0.05)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      ctx.font = "500 10px Inter, Hiragino Sans, Noto Sans JP, sans-serif";
      ctx.fillStyle = "#8b8b93";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText("Back", originX + stageW / 2, originY - 19);
      ctx.textBaseline = "top";
      ctx.fillText("Front / camera", originX + stageW / 2, originY + stageH + 22);

      for (const dancer of dancers) {
        if (dancer.visible === false) continue;
        const trail = trailsByTrack.get(dancer.track_id);
        if (!trail || trail.length < 2) continue;

        const memberId = resolveMemberId(dancer, doc.track_member_map);
        const member = memberId ? memberById.get(memberId) : undefined;
        const color = member?.color ?? "#94a3b8";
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
          ctx.strokeStyle = hexToRgba(color, segAlpha);
          ctx.lineWidth = isFocused ? 3.2 : 2.2;
          ctx.lineCap = "round";
          ctx.stroke();
        }
      }

      const hitNodes: HitNode[] = [];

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
        const color = member?.color ?? "#94a3b8";
        const isFocused = focusMemberId !== null && memberId === focusMemberId;
        const isDimmed = focusMemberId !== null && !isFocused;
        const isSelected = selectedTrackId === dancer.track_id;
        const isOccluded = Boolean(dancer.occluded);
        const jumpZ = dancer.z ?? 0;
        const isAirborne = jumpZ > 0.05;
        const jumpScale = isAirborne ? Math.min(1, jumpZ / 0.45) : 0;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.2 : isOccluded ? 0.88 : 1;

        const radius = (isFocused ? 11.5 : 9.5) + jumpScale * 2.8;

        if (isOccluded && !isSelected) {
          ctx.beginPath();
          ctx.arc(px, py, radius + 3.5, 0, Math.PI * 2);
          ctx.strokeStyle = hexToRgba(color, 0.7);
          ctx.lineWidth = 1.25;
          ctx.setLineDash([2.5, 2.5]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        if (isAirborne) {
          ctx.beginPath();
          ctx.arc(px, py, radius + 4.5 + jumpScale * 2, 0, Math.PI * 2);
          ctx.strokeStyle = hexToRgba(color, 0.72);
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        if (isSelected) {
          ctx.beginPath();
          ctx.arc(px, py, radius + 6.5, 0, Math.PI * 2);
          ctx.strokeStyle = "#ececef";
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
        ctx.font = "700 9.5px Inter, sans-serif";
        ctx.fillStyle = "#0f0f10";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(numText, px, py + 0.5);

        const label = member ? member.short_name : `#${dancer.track_id}`;
        ctx.font = "600 11px Inter, Hiragino Sans, Noto Sans JP, sans-serif";
        const labelW = ctx.measureText(label).width + 10;
        const labelH = 17;
        const labelX = px - labelW / 2;
        const labelY = py + radius + 4;

        ctx.fillStyle = "rgba(15, 15, 16, 0.8)";
        ctx.beginPath();
        ctx.roundRect(labelX, labelY, labelW, labelH, 4);
        ctx.fill();

        ctx.fillStyle = isSelected ? "#ececef" : color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, px, labelY + labelH / 2 + 0.5);

        ctx.restore();
      }

      hitNodesRef.current = hitNodes;
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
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

  return (
    <section className={`flex min-h-0 flex-col ${className}`}>
      <div ref={containerRef} className="relative min-h-0 flex-1 overflow-hidden rounded-lg bg-surface">
        <canvas ref={canvasRef} onClick={handleClick} className="h-full w-full cursor-pointer" />
      </div>
    </section>
  );
}
