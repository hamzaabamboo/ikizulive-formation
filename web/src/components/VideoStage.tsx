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

  useEffect(() => {
    const box = boxRef.current;
    const canvas = canvasRef.current;
    if (!box || !canvas) return;

    const draw = () => {
      const rect = box.getBoundingClientRect();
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
      if (!showOverlay || (source.kind === "none" && loading)) return;
      drawOverlay(ctx, geometryOf(rect), {
        doc,
        dancers,
        memberById,
        focusMemberId,
        selectedTrackId,
      });
    };

    const geometryOf = (rect: { width: number; height: number }): OverlayGeometry => {
      const video = videoRef.current;
      const mediaW = video && video.videoWidth > 0 ? video.videoWidth : doc.video.width || 1280;
      const mediaH = video && video.videoHeight > 0 ? video.videoHeight : doc.video.height || 720;
      return {
        fit: computeContainRect(rect.width, rect.height, mediaW, mediaH),
        mediaW,
        mediaH,
        mirror,
      };
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(box);
    return () => ro.disconnect();
  }, [dancers, doc, focusMemberId, loading, memberById, mirror, selectedTrackId, showOverlay, source.kind]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const box = boxRef.current;
    if (!box) return;
    if (!showOverlay) {
      onTogglePlay();
      return;
    }
    const rect = box.getBoundingClientRect();
    const video = videoRef.current;
    const mediaW = video && video.videoWidth > 0 ? video.videoWidth : doc.video.width || 1280;
    const mediaH = video && video.videoHeight > 0 ? video.videoHeight : doc.video.height || 720;
    const track = pickTrack(
      { fit: computeContainRect(rect.width, rect.height, mediaW, mediaH), mediaW, mediaH, mirror },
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
      className="@container relative mx-auto video-box aspect-video flex-none overflow-hidden rounded-lg bg-black shell:w-[min(100%,calc(100cqh*16/9))]"
    >
      <div
        className={`absolute inset-0 transition-transform duration-150 ${mirror ? "-scale-x-100" : ""}`}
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
          className="btn btn-secondary absolute right-2 top-2 max-w-[calc(100%-1rem)] bg-black/60 min-w-9 px-0 backdrop-blur-sm hover:!bg-black/80 @sm:px-3"
        >
          {showOverlay ? <Eye className="h-4 w-4" aria-hidden="true" /> : <EyeOff className="h-4 w-4" aria-hidden="true" />}
          <span className="hidden @sm:inline">Overlay</span>
        </button>
      )}
    </div>
  );
}
