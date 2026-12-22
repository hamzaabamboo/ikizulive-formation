import { useEffect, useRef } from "react";
import { Eye, EyeOff, Upload } from "lucide-react";
import type { DancerObservation, FormationDocument, Member } from "@shared/schema/formation.ts";
import type { VideoSource } from "../hooks/useFormationSource";
import {
  computeContainRect,
  drawOverlay,
  pickTrack,
  type OverlayGeometry,
} from "../lib/videoOverlay";
import {
  createFileClock,
  createYouTubeClock,
  type VideoClock,
  type VideoClockHandlers,
} from "../lib/videoClock";
import { trackKeyAction } from "../lib/trackCycle";
import { createLabelLayout } from "../lib/labelLayout";
import { followTransform, viewRect, type CropPath } from "../lib/cropPath";

interface VideoStageProps {
  source: VideoSource;
  loading: boolean;
  doc: FormationDocument;
  dancers: DancerObservation[];
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  showOverlay: boolean;
  stalled: boolean;
  followPath: CropPath | null;
  getTime: () => number;
  clockHandlers: Omit<VideoClockHandlers, "onError">;
  onClock: (clock: VideoClock | null) => void;
  onError: (message: string) => void;
  onToggleOverlay: () => void;
  onTogglePlay: () => void;
  onSelectTrack: (trackId: number | null) => void;
  onPickVideoFile: () => void;
}

export function VideoStage({
  source,
  loading,
  doc,
  dancers,
  memberById,
  focusMemberId,
  selectedTrackId,
  mirror,
  showOverlay,
  stalled,
  followPath,
  getTime,
  clockHandlers,
  onClock,
  onError,
  onToggleOverlay,
  onTogglePlay,
  onSelectTrack,
  onPickVideoFile,
}: VideoStageProps) {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const zoomRef = useRef<HTMLDivElement | null>(null);
  const labelsRef = useRef(createLabelLayout());
  const getTimeRef = useRef(getTime);
  getTimeRef.current = getTime;
  const onClockRef = useRef(onClock);
  onClockRef.current = onClock;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const youtubeId = source.kind === "youtube" ? source.id : null;
  const fileUrl = source.kind === "file" ? source.url : null;

  useEffect(() => {
    const container = hostRef.current;
    if (!youtubeId || !container) return;
    let cancelled = false;
    let created: VideoClock | null = null;
    createYouTubeClock({
      container,
      videoId: youtubeId,
      width: "100%",
      height: "100%",
      handlers: { ...clockHandlers, onError: (m) => onErrorRef.current(m) },
    })
      .then((clock) => {
        if (cancelled) {
          clock.destroy();
          return;
        }
        created = clock;
        onClockRef.current(clock);
      })
      .catch((err: unknown) => {
        if (!cancelled) onErrorRef.current(err instanceof Error ? err.message : "Player failed");
      });
    return () => {
      cancelled = true;
      created?.destroy();
      onClockRef.current(null);
    };
  }, [clockHandlers, youtubeId]);

  useEffect(() => {
    const video = videoRef.current;
    if (!fileUrl || !video) return;
    const clock = createFileClock(video, { ...clockHandlers, onError: (m) => onErrorRef.current(m) });
    onClockRef.current(clock);
    return () => {
      clock.destroy();
      onClockRef.current(null);
    };
  }, [clockHandlers, fileUrl]);

  const geometryAt = (rect: { width: number; height: number }): OverlayGeometry => {
    const video = videoRef.current;
    const mediaW = doc.video.width || video?.videoWidth || 1280;
    const mediaH = doc.video.height || video?.videoHeight || 720;
    const fit = computeContainRect(rect.width, rect.height, video?.videoWidth || mediaW, video?.videoHeight || mediaH);
    if (!followPath) return { fit, mediaW, mediaH, mirror };
    const fps = doc.video.fps || 30;
    const frame = (getTimeRef.current() - (doc.frames[0]?.t ?? 0)) * fps;
    const zoom = followTransform(viewRect(followPath, frame, mediaW, mediaH), mediaW, mediaH, fit, mirror);
    const zoomEl = zoomRef.current;
    if (zoomEl) zoomEl.style.transform = `translate(${zoom.tx}px, ${zoom.ty}px) scale(${zoom.k})`;
    return { fit: zoom.fit, mediaW, mediaH, mirror };
  };
  const geometryAtRef = useRef(geometryAt);
  geometryAtRef.current = geometryAt;

  useEffect(() => {
    const box = boxRef.current;
    const canvas = canvasRef.current;
    if (!box || !canvas) return;
    const zoomEl = zoomRef.current;
    let raf = 0;

    const draw = () => {
      const rect = box.getBoundingClientRect();
      const geometry = geometryAtRef.current(rect);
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
      if (!showOverlay || stalled || (source.kind === "none" && loading)) return;
      drawOverlay(ctx, geometry, {
        doc,
        dancers,
        memberById,
        focusMemberId,
        selectedTrackId,
        labels: labelsRef.current,
      });
      if (followPath || labelsRef.current.settled) return;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    };

    draw();
    const tick = () => {
      raf = requestAnimationFrame(tick);
      draw();
    };
    if (followPath) raf = requestAnimationFrame(tick);
    const ro = new ResizeObserver(draw);
    ro.observe(box);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      if (zoomEl) zoomEl.style.transform = "";
    };
  }, [dancers, doc, focusMemberId, followPath, loading, memberById, mirror, selectedTrackId, showOverlay, source.kind, stalled]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const box = boxRef.current;
    if (!box) return;
    if (!showOverlay) {
      onTogglePlay();
      return;
    }
    const rect = box.getBoundingClientRect();
    const track = pickTrack(
      geometryAt(rect),
      dancers,
      e.clientX - rect.left,
      e.clientY - rect.top,
    );
    if (track !== null) onSelectTrack(track);
    else onTogglePlay();
  };

  const handleCanvasKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      onTogglePlay();
      return;
    }
    if (!showOverlay) return;
    const action = trackKeyAction(e.key, dancers, selectedTrackId, mirror);
    if (!action.handled) return;
    e.preventDefault();
    onSelectTrack(action.trackId ?? null);
  };

  return (
    <div
      ref={boxRef}
      className="@container relative mx-auto video-box aspect-video flex-none overflow-hidden rounded-lg bg-black shell:w-[min(100%,calc(100cqh*16/9))] shell:rounded-none"
    >
      <div ref={zoomRef} className="absolute inset-0 origin-top-left will-change-transform">
        <div
          className={`h-full w-full transition-transform duration-150 ${mirror ? "-scale-x-100" : ""}`}
        >
          {source.kind === "youtube" && <div ref={hostRef} className="yt-host h-full w-full" />}
          {source.kind === "file" && (
            <video
              ref={videoRef}
              src={source.url}
              playsInline
              preload="auto"
              className="h-full w-full object-contain"
            />
          )}
        </div>
      </div>

      {source.kind === "none" && (
        <div
          role="status"
          className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-black px-6 text-center"
        >
          <p className="text-sm text-soft">
            {loading
              ? "Loading song"
              : "No video loaded. Stage views run on the demo clock. Load an .mp4 to see the footage."}
          </p>
          {!loading && (
            <button type="button" onClick={onPickVideoFile} className="btn btn-secondary">
              <Upload className="h-4 w-4" aria-hidden="true" />
              Load .mp4
            </button>
          )}
        </div>
      )}

      <canvas
        ref={canvasRef}
        onClick={handleCanvasClick}
        onKeyDown={handleCanvasKeyDown}
        tabIndex={source.kind === "none" ? -1 : 0}
        role="group"
        aria-label="Video. Space plays or pauses. Left and right arrows pick a dancer, Escape clears."
        className={`absolute inset-0 h-full w-full -outline-offset-2 ${
          source.kind === "none" ? "pointer-events-none" : showOverlay ? "cursor-crosshair" : "cursor-pointer"
        }`}
      />

      {source.kind !== "none" && (
        <button
          type="button"
          onClick={onToggleOverlay}
          aria-pressed={showOverlay}
          aria-label="Overlay"
          className="btn btn-plate absolute right-2 top-2 min-w-11 px-0 @sm:px-3"
        >
          {showOverlay ? <Eye className="h-4 w-4" aria-hidden="true" /> : <EyeOff className="h-4 w-4" aria-hidden="true" />}
          <span className="hidden @sm:inline">Overlay</span>
        </button>
      )}
    </div>
  );
}
