import { useEffect, useMemo, useRef, useState } from "react";
import type { FormationDocument, Member } from "@shared/schema/formation.ts";
import { buildCropPath, sampleAt, CROP_ASPECT, type CropPath } from "../lib/cropPath";
import { createYouTubeClock, type VideoClock } from "../lib/videoClock";

interface MemberCamProps {
  clock: VideoClock | null;
  videoId: string | null;
  getTime: () => number;
  isPlaying: boolean;
  playbackRate: number;
  doc: FormationDocument;
  roster: Member[];
  focusMemberId: string | null;
  mirror: boolean;
  active: boolean;
}

const OUT_W = 360;
const OUT_H = 640;
const DRIFT_LIMIT_SEC = 0.15;
const RESEEK_COOLDOWN_MS = 600;

function cropRect(path: CropPath, frame: number, mediaW: number, mediaH: number) {
  const crop = sampleAt(path, frame);
  const sh = Math.min(crop.h, mediaH);
  const sw = Math.min(sh * CROP_ASPECT, mediaW);
  return {
    sx: Math.min(Math.max(crop.cx - sw / 2, 0), mediaW - sw),
    sy: Math.min(Math.max(crop.cy - sh / 2, 0), mediaH - sh),
    sw,
    sh,
  };
}

function CanvasCrop({
  video,
  path,
  fps,
  firstT,
  mirror,
  active,
}: {
  video: HTMLVideoElement;
  path: CropPath;
  fps: number;
  firstT: number;
  mirror: boolean;
  active: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!active) return;
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const ctx = canvasRef.current?.getContext("2d");
      if (!ctx || video.readyState < 2) return;
      const { sx, sy, sw, sh } = cropRect(
        path,
        (video.currentTime - firstT) * fps,
        video.videoWidth,
        video.videoHeight,
      );
      ctx.save();
      if (mirror) {
        ctx.translate(OUT_W, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, OUT_W, OUT_H);
      ctx.restore();
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [active, firstT, fps, mirror, path, video]);

  return (
    <canvas ref={canvasRef} width={OUT_W} height={OUT_H} className="h-full w-full object-contain" />
  );
}

function YouTubeCrop({
  videoId,
  path,
  fps,
  firstT,
  mediaW,
  mediaH,
  mirror,
  getTime,
  isPlaying,
  playbackRate,
  active,
}: {
  videoId: string;
  path: CropPath;
  fps: number;
  firstT: number;
  mediaW: number;
  mediaH: number;
  mirror: boolean;
  getTime: () => number;
  isPlaying: boolean;
  playbackRate: number;
  active: boolean;
}) {
  const boxRef = useRef<HTMLDivElement>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const innerRef = useRef<HTMLDivElement>(null);
  const camRef = useRef<VideoClock | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const playingRef = useRef(isPlaying);
  playingRef.current = isPlaying;
  const rateRef = useRef(playbackRate);
  rateRef.current = playbackRate;
  const getTimeRef = useRef(getTime);
  getTimeRef.current = getTime;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let cancelled = false;
    let created: VideoClock | null = null;
    createYouTubeClock({
      container: host,
      videoId,
      width: mediaW,
      height: mediaH,
      startSeconds: getTimeRef.current(),
      handlers: {
        onPlayingChange: () => {},
        onEnded: () => {},
        onDuration: () => {},
        onError: () => {},
      },
    })
      .then((cam) => {
        if (cancelled) {
          cam.destroy();
          return;
        }
        created = cam;
        cam.setMuted(true);
        cam.setVolume(0);
        cam.setRate(rateRef.current);
        cam.seek(getTimeRef.current());
        if (playingRef.current) cam.play();
        camRef.current = cam;
        setReady(true);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
      camRef.current = null;
      setReady(false);
      setFailed(false);
      created?.destroy();
    };
  }, [mediaH, mediaW, videoId]);

  useEffect(() => {
    const cam = camRef.current;
    if (!cam) return;
    if (isPlaying && active) cam.play();
    else cam.pause();
  }, [active, isPlaying, ready]);

  useEffect(() => {
    camRef.current?.setRate(playbackRate);
  }, [playbackRate]);

  useEffect(() => {
    if (!active) return;
    let raf = 0;
    let lastSeek = 0;
    const frame = () => {
      raf = requestAnimationFrame(frame);
      const box = boxRef.current;
      const inner = innerRef.current;
      if (!box || !inner) return;
      const main = getTimeRef.current();
      const { sx, sy, sw } = cropRect(path, (main - firstT) * fps, mediaW, mediaH);
      const scale = box.clientWidth / sw;
      inner.style.transform = `translate(${-sx * scale}px, ${-sy * scale}px) scale(${scale})`;

      const cam = camRef.current;
      if (!cam) return;
      const wall = performance.now();
      if (Math.abs(cam.now() - main) > DRIFT_LIMIT_SEC && wall - lastSeek > RESEEK_COOLDOWN_MS) {
        lastSeek = wall;
        cam.seek(main);
      }
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [active, fps, firstT, mediaH, mediaW, path]);

  return (
    <div
      ref={boxRef}
      className={`relative h-full w-full overflow-hidden ${mirror ? "-scale-x-100" : ""}`}
    >
      <div
        ref={innerRef}
        className="absolute left-0 top-0 origin-top-left will-change-transform"
        style={{ width: mediaW, height: mediaH }}
      >
        <div ref={hostRef} className="yt-host h-full w-full" />
      </div>
      {!ready && (
        <p role="status" className="absolute inset-0 flex items-center justify-center bg-black px-4 text-center text-sm text-soft">
          {failed ? "Member cam failed to load. Deselect the member and pick again to retry." : "Loading member cam"}
        </p>
      )}
    </div>
  );
}

export function MemberCam({
  clock,
  videoId,
  getTime,
  isPlaying,
  playbackRate,
  doc,
  roster,
  focusMemberId,
  mirror,
  active,
}: MemberCamProps) {
  const everActiveRef = useRef(false);
  if (active) everActiveRef.current = true;
  const member = roster.find((m) => m.id === focusMemberId) ?? null;
  const path = useMemo(() => (member ? buildCropPath(doc, member.id) : null), [doc, member]);
  const fps = doc.video.fps || 30;
  const firstT = doc.frames[0]?.t ?? 0;

  if (!everActiveRef.current) return null;

  if (!member || !path) {
    return (
      <div role="status" className="flex h-full items-center justify-center px-6 text-center text-sm text-soft">
        {member
          ? `No tracked footage of ${member.short_name} in this song. Pick another member.`
          : "No member picked. Choose a member in the Focus member row to see a vertical crop that follows them."}
      </div>
    );
  }

  const fileVideo = clock?.kind === "file" ? (clock.videoElement ?? null) : null;

  return (
    <div className="flex h-full min-h-0 items-center justify-center">
      <div
        className="h-full max-w-full overflow-hidden rounded-lg bg-black"
        style={{ aspectRatio: `${OUT_W} / ${OUT_H}`, boxShadow: `0 0 0 2px ${member.color}` }}
      >
        {fileVideo ? (
          <CanvasCrop video={fileVideo} path={path} fps={fps} firstT={firstT} mirror={mirror} active={active} />
        ) : videoId ? (
          <YouTubeCrop
            key={videoId}
            videoId={videoId}
            path={path}
            fps={fps}
            firstT={firstT}
            mediaW={doc.video.width || 1920}
            mediaH={doc.video.height || 1080}
            mirror={mirror}
            getTime={getTime}
            isPlaying={isPlaying}
            playbackRate={playbackRate}
            active={active}
          />
        ) : (
          <div role="status" className="flex h-full items-center justify-center px-4 text-center text-sm text-soft">
            Load an .mp4 from the Files menu to see the member cam
          </div>
        )}
      </div>
    </div>
  );
}
