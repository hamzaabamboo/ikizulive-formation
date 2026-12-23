import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import {
  getBarTickTimes,
  getCurrentSegment,
  getSegmentStyle,
  type LoopRange,
} from "../lib/musicGrid";
import { clampToRange, type PlayRange } from "../lib/playRange";
import { useMediaQuery } from "../hooks/useMediaQuery";
import { token, withAlpha } from "../lib/theme";

export type LoopMode = "none" | "bar" | "section";

interface MusicTimelineProps {
  audio: AudioGrid;
  currentTime: number;
  duration: number;
  range: PlayRange;
  loopRange: LoopRange | null;
  loopMode: LoopMode;
  onSeek: (t: number) => void;
  onSelectSegment: (segment: MusicSegment) => void;
}

const LABEL_PAD_PX = 16;
const BAR_TICK_PX = 13;
const RMS_HZ = 30;

function labelFits(label: string, widthPx: number): boolean {
  let textPx = 0;
  for (const ch of label) textPx += ch.charCodeAt(0) > 0x2e80 ? 12 : 7;
  return widthPx >= textPx + LABEL_PAD_PX;
}

export function MusicTimeline({
  audio,
  currentTime,
  duration,
  range,
  loopRange,
  loopMode,
  onSeek,
  onSelectSegment,
}: MusicTimelineProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDraggingRef = useRef(false);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const [trackWidth, setTrackWidth] = useState(0);
  const flowStrip = useMediaQuery("(max-width: 639px), (pointer: coarse)");

  const { start: from, end: to } = range;
  const span = Math.max(0.1, to - from);
  const segments = useMemo(
    () =>
      (audio.segments ?? [])
        .map((seg) => ({ seg, sec: Math.min(to, seg.end) - Math.max(from, seg.start) }))
        .filter(({ sec }) => sec > 0),
    [audio, from, to],
  );
  const currentSegment = useMemo(() => getCurrentSegment(audio, currentTime), [audio, currentTime]);
  const barTicks = useMemo(
    () => getBarTickTimes(audio, duration).filter((t) => t >= from && t < to),
    [audio, duration, from, to],
  );

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(() => setTrackWidth(container.clientWidth));
    ro.observe(container);
    setTrackWidth(container.clientWidth);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!flowStrip) return;
    stripRef.current?.querySelector<HTMLElement>('[aria-current="true"]')?.scrollIntoView({
      block: "nearest",
      inline: "nearest",
    });
  }, [flowStrip, currentSegment]);

  const seekFromClientX = useCallback(
    (clientX: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      onSeek(from + Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * span);
    },
    [from, onSeek, span],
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

      const timeToX = (t: number) => Math.max(0, Math.min(w, ((t - from) / span) * w));

      if (loopRange && loopMode !== "none") {
        const lx1 = timeToX(loopRange.start);
        const lx2 = timeToX(loopRange.end);
        ctx.fillStyle = withAlpha(token("--color-accent"), 0.16);
        ctx.fillRect(lx1, 0, Math.max(2, lx2 - lx1), h);
        ctx.fillStyle = token("--color-accent");
        ctx.fillRect(lx1, 0, 2, h);
        ctx.fillRect(Math.max(lx1, lx2 - 2), 0, 2, h);
      }

      ctx.strokeStyle = withAlpha(token("--color-fg"), 0.14);
      ctx.lineWidth = 1;
      for (const bt of barTicks) {
        const x = Math.round(timeToX(bt)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, h - BAR_TICK_PX);
        ctx.lineTo(x, h);
        ctx.stroke();
      }

      const playheadX = timeToX(currentTime);
      const midY = h * 0.5;
      const rms = audio.rms_30hz?.slice(Math.round(from * RMS_HZ), Math.round(to * RMS_HZ));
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
          ctx.fillStyle = px <= playheadX ? token("--color-soft") : token("--color-edge");
          ctx.fillRect(px, midY - half, 2, half * 2);
        }
      } else {
        ctx.fillStyle = token("--color-edge");
        ctx.fillRect(0, midY - 1, w, 2);
        ctx.fillStyle = token("--color-soft");
        ctx.fillRect(0, midY - 1, playheadX, 2);
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [audio, barTicks, currentTime, from, loopMode, loopRange, span, to]);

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
      onSeek(clampToRange(range, currentTime - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      onSeek(clampToRange(range, currentTime + 1));
    }
  };

  const playheadPct = Math.max(0, Math.min(100, ((currentTime - from) / span) * 100));

  return (
    <div ref={containerRef} className="relative flex w-full flex-col overflow-hidden rounded-md border border-line bg-surface shell:flex-1">
      {segments.length > 0 && (
        <div
          ref={stripRef}
          role="group"
          aria-label="Song sections"
          className={
            flowStrip
              ? "section-strip no-scrollbar flex w-full gap-1 overflow-x-auto border-b border-ink p-1"
              : "section-strip relative flex h-7 w-full shrink-0 border-b border-ink"
          }
        >
          {segments.map(({ seg, sec }, idx) => {
            const label = getSegmentStyle(seg.label).displayLabel;
            const widthPx = (sec / span) * trackWidth;
            const showLabel = flowStrip || labelFits(label, widthPx);
            return (
              <button
                key={`${seg.label}-${seg.start}-${idx}`}
                type="button"
                onClick={() => onSelectSegment(seg)}
                aria-current={currentSegment === seg ? "true" : undefined}
                aria-label={label}
                title={label}
                style={flowStrip ? undefined : { width: `${(sec / span) * 100}%` }}
                className={
                  flowStrip
                    ? "btn btn-quiet shrink-0 px-4"
                    : "min-w-0 -outline-offset-2 truncate border-r border-ink px-2 text-left text-xs transition-colors hover:bg-raised aria-[current=true]:bg-raised aria-[current=true]:text-fg text-mute"
                }
              >
                {showLabel ? label : null}
              </button>
            );
          })}
        </div>
      )}
      <div className="relative h-11 shell:h-auto shell:min-h-11 shell:flex-1">
        <canvas
          ref={canvasRef}
          role="slider"
          tabIndex={0}
          aria-label="Timeline scrubber"
          aria-valuemin={0}
          aria-valuemax={Number(span.toFixed(2))}
          aria-valuenow={Number((currentTime - from).toFixed(2))}
          onKeyDown={handleKeyDown}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="absolute inset-0 h-full w-full cursor-pointer touch-none -outline-offset-2"
        />
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-accent"
          style={{ left: `${playheadPct}%` }}
        />
      </div>
    </div>
  );
}
