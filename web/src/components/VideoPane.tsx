import { useEffect, useRef } from "react";
import { Eye, EyeOff, FlipHorizontal2, Upload, Video } from "lucide-react";
import {
  COCO_SKELETON_EDGES,
  type DancerObservation,
  type FormationDocument,
  type Member,
} from "@shared/schema/formation.ts";
import { resolveMemberId } from "../lib/formationLookup";

interface VideoPaneProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoUrl: string | null;
  doc: FormationDocument;
  dancers: DancerObservation[];
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  showOverlay: boolean;
  onToggleOverlay: () => void;
  onSelectTrack: (trackId: number) => void;
  onPickVideoFile: () => void;
  onVideoLoadedMetadata: () => void;
  onVideoEnded: () => void;
}

function computeContainRect(
  boxW: number,
  boxH: number,
  mediaW: number,
  mediaH: number,
): { x: number; y: number; w: number; h: number } {
  if (boxW <= 0 || boxH <= 0 || mediaW <= 0 || mediaH <= 0) {
    return { x: 0, y: 0, w: boxW, h: boxH };
  }
  const scale = Math.min(boxW / mediaW, boxH / mediaH);
  const w = mediaW * scale;
  const h = mediaH * scale;
  return {
    x: (boxW - w) / 2,
    y: (boxH - h) / 2,
    w,
    h,
  };
}

export function VideoPane({
  videoRef,
  videoUrl,
  doc,
  dancers,
  memberById,
  focusMemberId,
  selectedTrackId,
  mirror,
  showOverlay,
  onToggleOverlay,
  onSelectTrack,
  onPickVideoFile,
  onVideoLoadedMetadata,
  onVideoEnded,
}: VideoPaneProps) {
  const stageBoxRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const box = stageBoxRef.current;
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

      if (!showOverlay) return;

      const videoEl = videoRef.current;
      const mediaW =
        videoEl && videoEl.videoWidth > 0
          ? videoEl.videoWidth
          : doc.video.width || 1280;
      const mediaH =
        videoEl && videoEl.videoHeight > 0
          ? videoEl.videoHeight
          : doc.video.height || 720;

      const fit = computeContainRect(rect.width, rect.height, mediaW, mediaH);
      const mapX = (px: number) =>
        mirror
          ? fit.x + fit.w - (px / mediaW) * fit.w
          : fit.x + (px / mediaW) * fit.w;
      const mapY = (py: number) => fit.y + (py / mediaH) * fit.h;

      for (const dancer of dancers) {
        if (dancer.visible === false || dancer.occluded) continue;
        const memberId = resolveMemberId(dancer, doc.track_member_map);
        const member = memberId ? memberById.get(memberId) : undefined;
        const color = member?.color ?? "#94a3b8";
        const isFocused = focusMemberId !== null && memberId === focusMemberId;
        const isDimmed = focusMemberId !== null && !isFocused;
        const isSelected = selectedTrackId === dancer.track_id;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.18 : isFocused ? 1 : 0.88;

        if (dancer.keypoints.length >= 17) {
          ctx.strokeStyle = color;
          ctx.lineWidth = isFocused ? 2.6 : 1.7;
          ctx.lineCap = "round";
          for (const [aIdx, bIdx] of COCO_SKELETON_EDGES) {
            const kpA = dancer.keypoints[aIdx];
            const kpB = dancer.keypoints[bIdx];
            if (!kpA || !kpB || kpA[2] < 0.3 || kpB[2] < 0.3) continue;
            ctx.beginPath();
            ctx.moveTo(mapX(kpA[0]), mapY(kpA[1]));
            ctx.lineTo(mapX(kpB[0]), mapY(kpB[1]));
            ctx.stroke();
          }

          ctx.fillStyle = color;
          for (const kp of dancer.keypoints) {
            if (kp[2] < 0.3) continue;
            ctx.beginPath();
            ctx.arc(mapX(kp[0]), mapY(kp[1]), isFocused ? 3 : 2, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        const fx = mapX(dancer.foot_uv[0]);
        const fy = mapY(dancer.foot_uv[1]);
        ctx.beginPath();
        ctx.arc(fx, fy, isSelected || isFocused ? 5.5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        if (isSelected) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        if (dancer.partial === true) {
          ctx.save();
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
            const anchorText = dancer.anchor;
            const anchorW = ctx.measureText(anchorText).width + 8;
            ctx.fillStyle = "rgba(7, 8, 13, 0.72)";
            ctx.beginPath();
            ctx.roundRect(fx - anchorW / 2, fy + 10, anchorW, 13, 3);
            ctx.fill();
            ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(anchorText, fx, fy + 16.5);
          }
          ctx.restore();
        }

        const [x1, y1, x2] = dancer.bbox;
        const bx = mirror ? mapX(x2) : mapX(x1);
        const bw = Math.abs(mapX(x2) - mapX(x1));
        const by = mapY(y1);

        const label = member ? member.short_name : `#${dancer.track_id}`;
        ctx.font = "600 11px Inter, Hiragino Sans, Noto Sans JP, sans-serif";
        const textW = ctx.measureText(label).width;
        const pillW = textW + 12;
        const pillH = 19;
        const pillX = bx + bw / 2 - pillW / 2;
        const pillY = Math.max(fit.y + 4, by - pillH - 4);

        ctx.fillStyle = "rgba(7, 8, 13, 0.85)";
        ctx.strokeStyle = isSelected ? "#ffffff" : color;
        ctx.lineWidth = isSelected ? 1.6 : 1;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pillX + pillW / 2, pillY + pillH / 2 + 0.5);
        ctx.restore();
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(box);
    return () => ro.disconnect();
  }, [dancers, doc, focusMemberId, memberById, mirror, selectedTrackId, showOverlay, videoRef]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!showOverlay) return;
    const box = stageBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    const videoEl = videoRef.current;
    const mediaW =
      videoEl && videoEl.videoWidth > 0 ? videoEl.videoWidth : doc.video.width || 1280;
    const mediaH =
      videoEl && videoEl.videoHeight > 0
        ? videoEl.videoHeight
        : doc.video.height || 720;
    const fit = computeContainRect(rect.width, rect.height, mediaW, mediaH);
    const mapX = (px: number) =>
      mirror
        ? fit.x + fit.w - (px / mediaW) * fit.w
        : fit.x + (px / mediaW) * fit.w;
    const mapY = (py: number) => fit.y + (py / mediaH) * fit.h;

    let closestTrack: number | null = null;
    let closestDist = 42;
    for (const dancer of dancers) {
      if (dancer.visible === false || dancer.occluded) continue;
      const cx = (mapX(dancer.bbox[0]) + mapX(dancer.bbox[2])) / 2;
      const cy = (mapY(dancer.bbox[1]) + mapY(dancer.bbox[3])) / 2;
      const dist = Math.hypot(clickX - cx, clickY - cy);
      if (dist < closestDist) {
        closestDist = dist;
        closestTrack = dancer.track_id;
      }
    }
    if (closestTrack !== null) {
      onSelectTrack(closestTrack);
    }
  };

  return (
    <section className="flex flex-col overflow-hidden rounded-xl border border-white/10 bg-[#0c0e16] lg:min-h-0">
      <div className="flex items-center justify-between gap-2 border-b border-white/8 px-3 py-1.5 sm:px-3.5 sm:py-2">
        <div className="flex min-w-0 items-center gap-2">
          <Video className="h-4 w-4 shrink-0 text-sky-400" />
          <span className="truncate text-xs font-semibold tracking-wider text-zinc-200 uppercase">
            Reference Video
          </span>
          {mirror && (
            <span className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              <FlipHorizontal2 className="h-3 w-3" />
              MIRROR
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onToggleOverlay}
          className={`inline-flex shrink-0 items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
            showOverlay
              ? "border-sky-400/40 bg-sky-500/15 text-sky-200"
              : "border-white/10 bg-white/5 text-zinc-400 hover:text-zinc-200"
          }`}
        >
          {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          Overlay
        </button>
      </div>

      <div
        ref={stageBoxRef}
        className="studio-grid-bg relative flex aspect-video w-full items-center justify-center overflow-hidden bg-[#06070b] lg:aspect-auto lg:min-h-[260px] lg:flex-1"
      >
        {videoUrl ? (
          <video
            ref={videoRef}
            src={videoUrl}
            playsInline
            preload="auto"
            onLoadedMetadata={onVideoLoadedMetadata}
            onEnded={onVideoEnded}
            className={`h-full w-full object-contain transition-transform duration-150 ${
              mirror ? "-scale-x-100" : ""
            }`}
          />
        ) : (
          <div className="pointer-events-none flex flex-col items-center gap-2 px-4 text-center">
            <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-[11px] font-medium text-zinc-300">
              Synthetic 10-member demo active
            </div>
            <p className="max-w-xs text-xs text-zinc-500">
              Stage radar animates on demo clock. Load a local .mp4 to sync video playback.
            </p>
            <button
              type="button"
              onClick={onPickVideoFile}
              className="pointer-events-auto mt-1 inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/8 px-3 py-1.5 text-xs font-medium text-zinc-100 transition hover:bg-white/14"
            >
              <Upload className="h-3.5 w-3.5" />
              Load .mp4 Video
            </button>
          </div>
        )}

        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          className={`absolute inset-0 h-full w-full ${
            showOverlay ? "pointer-events-auto cursor-crosshair" : "pointer-events-none"
          }`}
        />
      </div>
    </section>
  );
}
