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

const PLAYED = "#8b8b93";
const UNPLAYED = "#3a3a40";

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
  const currentSegment = useMemo(() => getCurrentSegment(audio, currentTime), [audio, currentTime]);
  const barTicks = useMemo(() => getBarTickTimes(audio, safeDuration), [audio, safeDuration]);

  const seekFromClientX = useCallback(
    (clientX: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      onSeek(Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * safeDuration);
    },
    [onSeek, safeDuration],
  );

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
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

      const timeToX = (t: number) => Math.max(0, Math.min(w, (t / safeDuration) * w));

      if (loopRange && loopMode !== "none") {
        const lx1 = timeToX(loopRange.start);
        const lx2 = timeToX(loopRange.end);
        ctx.fillStyle = "rgba(245, 197, 66, 0.12)";
        ctx.fillRect(lx1, 0, Math.max(2, lx2 - lx1), h);
        ctx.fillStyle = "#f5c542";
        ctx.fillRect(lx1, 0, 2, h);
        ctx.fillRect(Math.max(lx1, lx2 - 2), 0, 2, h);
      }

      ctx.strokeStyle = "rgba(236, 236, 239, 0.08)";
      ctx.lineWidth = 1;
      for (const bt of barTicks) {
        const x = Math.round(timeToX(bt)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, h * 0.7);
        ctx.lineTo(x, h);
        ctx.stroke();
      }

      const playheadX = timeToX(currentTime);
      const midY = h * 0.5;
      const rms = audio.rms_30hz;
      if (rms && rms.length > 1) {
        let maxRms = 0.05;
        for (let i = 0; i < rms.length; i++) if (rms[i] > maxRms) maxRms = rms[i];
        const stepPx = 3;
        const maxHalfH = h * 0.42;
        for (let px = 0; px < w; px += stepPx) {
          const idxStart = Math.floor((px / w) * rms.length);
          const idxEnd = Math.max(idxStart + 1, Math.ceil((Math.min(1, (px + stepPx) / w)) * rms.length));
          let peak = 0;
          for (let j = idxStart; j < Math.min(rms.length, idxEnd); j++) if (rms[j] > peak) peak = rms[j];
          const half = Math.max(1.5, Math.max(0.06, Math.min(1, peak / maxRms)) * maxHalfH);
          ctx.fillStyle = px <= playheadX ? PLAYED : UNPLAYED;
          ctx.fillRect(px, midY - half, 2, half * 2);
        }
      } else {
        ctx.fillStyle = UNPLAYED;
        ctx.fillRect(0, midY - 1, w, 2);
        ctx.fillStyle = PLAYED;
        ctx.fillRect(0, midY - 1, playheadX, 2);
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [audio, barTicks, currentTime, loopMode, loopRange, safeDuration]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    isDraggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isDraggingRef.current) seekFromClientX(e.clientX);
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

  const playheadPct = Math.max(0, Math.min(100, (currentTime / safeDuration) * 100));

  return (
    <div ref={containerRef} className="relative w-full overflow-hidden rounded-md bg-surface">
      {segments.length > 0 && (
        <div className="relative flex h-6 w-full border-b border-ink">
          {segments.map((seg, idx) => {
            const isActive = currentSegment === seg;
            return (
              <button
                key={`${seg.label}-${seg.start}-${idx}`}
                type="button"
                onClick={() => onSelectSegment(seg)}
                style={{ width: `${((seg.end - seg.start) / safeDuration) * 100}%` }}
                title={getSegmentStyle(seg.label).displayLabel}
                className={`min-w-0 truncate border-r border-ink px-1.5 text-left text-[11px] leading-6 transition-colors ${
                  isActive ? "bg-raised text-fg" : "text-mute hover:bg-raised/60"
                }`}
              >
                {getSegmentStyle(seg.label).displayLabel}
              </button>
            );
          })}
        </div>
      )}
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
        className="block h-10 w-full cursor-pointer touch-none focus:outline-none"
      />
      <div
        className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-accent"
        style={{ left: `${playheadPct}%` }}
      />
    </div>
  );
}
