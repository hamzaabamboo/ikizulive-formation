import { useCallback, useEffect, useMemo, useRef } from "react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import {
  getBarTickTimes,
  getCurrentSegment,
  getSegmentStyle,
  type LoopRange,
} from "../lib/musicGrid";

export type LoopMode = "none" | "bar" | "section";

interface MusicTimelineProps {
  audio: AudioGrid;
  currentTime: number;
  duration: number;
  loopRange: LoopRange | null;
  loopMode: LoopMode;
  onSeek: (t: number) => void;
  onSelectSegment: (segment: MusicSegment) => void;
}

export function MusicTimeline({
  audio,
  currentTime,
  duration,
  loopRange,
  loopMode,
  onSeek,
  onSelectSegment,
}: MusicTimelineProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDraggingRef = useRef(false);

  const safeDuration = Math.max(0.1, duration);
  const segments = audio.segments ?? [];
  const currentSegment = useMemo(
    () => getCurrentSegment(audio, currentTime),
    [audio, currentTime],
  );
  const barTicks = useMemo(
    () => getBarTickTimes(audio, safeDuration),
    [audio, safeDuration],
  );

  const seekFromClientX = useCallback(
    (clientX: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      onSeek(frac * safeDuration);
    },
    [onSeek, safeDuration],
  );

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, rect.width);
      const h = Math.max(1, rect.height);
      const targetW = Math.max(1, Math.round(w * dpr));
      const targetH = Math.max(1, Math.round(h * dpr));

      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      ctx.fillStyle = "#090b12";
      ctx.fillRect(0, 0, w, h);

      const timeToX = (t: number) =>
        Math.max(0, Math.min(w, (t / safeDuration) * w));

      for (const seg of segments) {
        const x1 = timeToX(seg.start);
        const x2 = timeToX(seg.end);
        const segW = x2 - x1;
        if (segW <= 0.5) continue;

        const style = getSegmentStyle(seg.label);
        const isActive = currentSegment === seg;
        ctx.fillStyle = style.bandFill;
        ctx.fillRect(x1, 0, segW, h);

        ctx.fillStyle = style.bandBorder;
        ctx.fillRect(x1, 0, segW, isActive ? 2.5 : 1.5);

        ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x1, 0);
        ctx.lineTo(x1, h);
        ctx.stroke();

        if (segW > 46) {
          ctx.font = "600 9px Inter, sans-serif";
          ctx.fillStyle = isActive
            ? style.accent
            : "rgba(226, 232, 240, 0.55)";
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText(style.displayLabel.toUpperCase(), x1 + 5, 4);
        }
      }

      const downbeats = audio.downbeats ?? [];
      if (downbeats.length > 0) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
        ctx.lineWidth = 1;
        for (const db of downbeats) {
          const x = Math.round(timeToX(db)) + 0.5;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, h);
          ctx.stroke();
        }
      }

      if (barTicks.length > 0) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
        ctx.lineWidth = 1;
        for (const bt of barTicks) {
          const x = Math.round(timeToX(bt)) + 0.5;
          ctx.beginPath();
          ctx.moveTo(x, h * 0.18);
          ctx.lineTo(x, h);
          ctx.stroke();
        }
      }

      const playheadX = timeToX(currentTime);
      const midY = h * 0.54;
      const rms = audio.rms_30hz;

      if (rms && rms.length > 1) {
        let maxRms = 0.05;
        for (let i = 0; i < rms.length; i++) {
          if (rms[i] > maxRms) maxRms = rms[i];
        }

        const stepPx = 3;
        const barWidth = 2;
        const maxBarHalfH = h * 0.34;

        for (let px = 0; px < w; px += stepPx) {
          const fracStart = px / w;
          const fracEnd = Math.min(1, (px + stepPx) / w);
          const idxStart = Math.floor(fracStart * rms.length);
          const idxEnd = Math.max(
            idxStart + 1,
            Math.ceil(fracEnd * rms.length),
          );

          let peak = 0;
          for (let j = idxStart; j < Math.min(rms.length, idxEnd); j++) {
            if (rms[j] > peak) peak = rms[j];
          }

          const norm = Math.max(0.06, Math.min(1, peak / maxRms));
          const barHalfH = Math.max(1.5, norm * maxBarHalfH);
          const barT = (px / w) * safeDuration;
          const seg = getCurrentSegment(audio, barT);
          const baseColor = seg ? getSegmentStyle(seg.label).accent : "#38bdf8";
          const isPlayed = px <= playheadX;

          ctx.fillStyle = baseColor;
          ctx.globalAlpha = isPlayed ? 0.9 : 0.38;
          ctx.fillRect(px, midY - barHalfH, barWidth, barHalfH * 2);
        }
        ctx.globalAlpha = 1;
      } else {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(w, midY);
        ctx.stroke();

        ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(playheadX, midY);
        ctx.stroke();
      }

      if (loopRange && loopMode !== "none") {
        const lx1 = timeToX(loopRange.start);
        const lx2 = timeToX(loopRange.end);
        const lw = Math.max(2, lx2 - lx1);
        const isSection = loopMode === "section";
        const loopColor = isSection ? "#22d3ee" : "#fbbf24";

        ctx.fillStyle = isSection
          ? "rgba(34, 211, 238, 0.14)"
          : "rgba(251, 191, 36, 0.14)";
        ctx.fillRect(lx1, 0, lw, h);

        ctx.strokeStyle = loopColor;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(lx1 + 1, 0);
        ctx.lineTo(lx1 + 1, h);
        ctx.moveTo(lx2 - 1, 0);
        ctx.lineTo(lx2 - 1, h);
        ctx.stroke();

        ctx.fillStyle = loopColor;
        ctx.fillRect(lx1, 0, Math.min(8, lw), 3);
        ctx.fillRect(Math.max(lx1, lx2 - 8), 0, Math.min(8, lw), 3);
        ctx.fillRect(lx1, h - 3, Math.min(8, lw), 3);
        ctx.fillRect(Math.max(lx1, lx2 - 8), h - 3, Math.min(8, lw), 3);
      }

      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.shadowColor = "rgba(251, 191, 36, 0.85)";
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.moveTo(playheadX, 0);
      ctx.lineTo(playheadX, h);
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.moveTo(playheadX - 4, 0);
      ctx.lineTo(playheadX + 4, 0);
      ctx.lineTo(playheadX, 6);
      ctx.closePath();
      ctx.fill();
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [
    audio,
    barTicks,
    currentSegment,
    currentTime,
    loopMode,
    loopRange,
    safeDuration,
    segments,
  ]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    isDraggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current) return;
    seekFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current) return;
    isDraggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      onSeek(Math.max(0, currentTime - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      onSeek(Math.min(safeDuration, currentTime + 1));
    }
  };

  return (
    <div className="flex flex-col gap-1.5">
      {segments.length > 0 && (
        <div className="no-scrollbar flex flex-nowrap items-center gap-1.5 overflow-x-auto py-0.5 md:flex-wrap md:overflow-visible md:py-0">
          {segments.map((seg, idx) => {
            const style = getSegmentStyle(seg.label);
            const isActive = currentSegment === seg;
            return (
              <button
                key={`${seg.label}-${seg.start}-${idx}`}
                type="button"
                onClick={() => onSelectSegment(seg)}
                style={
                  isActive
                    ? {
                        backgroundColor: style.pillActiveBg,
                        borderColor: style.pillActiveBorder,
                        color: style.pillText,
                      }
                    : undefined
                }
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-[11px] font-medium transition md:px-2 md:py-0.5 ${
                  isActive
                    ? "shadow-[0_0_10px_-3px_rgba(255,255,255,0.3)]"
                    : "border-white/10 bg-[#121522] text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                }`}
              >
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: style.accent }}
                />
                <span>{style.displayLabel}</span>
              </button>
            );
          })}
        </div>
      )}

      <div
        ref={containerRef}
        className="relative h-12 w-full overflow-hidden rounded-lg border border-white/10 bg-[#090b12] md:h-11"
      >
        <canvas
          ref={canvasRef}
          role="slider"
          tabIndex={0}
          aria-label="Timeline scrubber"
          aria-valuemin={0}
          aria-valuemax={safeDuration}
          aria-valuenow={Number(currentTime.toFixed(2))}
          onKeyDown={handleKeyDown}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="h-full w-full cursor-pointer touch-none focus:outline-none"
        />
      </div>
    </div>
  );
}
