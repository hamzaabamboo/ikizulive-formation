import { useEffect, useMemo, useRef } from "react";
import { Crosshair } from "lucide-react";
import type { FormationDocument, Member } from "@shared/schema/formation.ts";
import { buildCropPath, sampleAt } from "../lib/cropPath";

interface MemberCamProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  doc: FormationDocument;
  roster: Member[];
  focusMemberId: string | null;
  mirror: boolean;
}

const OUT_W = 360;
const OUT_H = 640;

export function MemberCam({ videoRef, doc, roster, focusMemberId, mirror }: MemberCamProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const member = roster.find((m) => m.id === focusMemberId) ?? null;
  const path = useMemo(() => (member ? buildCropPath(doc, member.id) : null), [doc, member]);
  const fps = doc.video.fps || 30;
  const firstT = doc.frames[0]?.t ?? 0;

  useEffect(() => {
    if (!path) return;
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const video = videoRef.current;
      const ctx = canvasRef.current?.getContext("2d");
      if (!video || !ctx || video.readyState < 2) return;
      const crop = sampleAt(path, (video.currentTime - firstT) * fps);
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const sh = Math.min(crop.h, vh);
      const sw = Math.min(sh * (OUT_W / OUT_H), vw);
      const sx = Math.min(Math.max(crop.cx - sw / 2, 0), vw - sw);
      const sy = Math.min(Math.max(crop.cy - sh / 2, 0), vh - sh);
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
  }, [path, mirror, videoRef, fps, firstT]);

  return (
    <section className="rounded-xl border border-white/10 bg-[#0c0e16] px-3 py-2.5 sm:px-3.5">
      <div className="flex items-center gap-2">
        <Crosshair className="h-4 w-4 text-sky-400" />
        <span className="text-xs font-semibold tracking-wider text-zinc-200 uppercase">Member Cam</span>
        <span className="text-xs text-zinc-500">
          {member ? member.short_name : "Pick a member in Focus"}
        </span>
      </div>
      {member && (
        <div className="mt-2 flex justify-center">
          <canvas
            ref={canvasRef}
            width={OUT_W}
            height={OUT_H}
            className="h-[min(60vh,480px)] w-auto rounded-lg border-2 bg-black"
            style={{ borderColor: member.color }}
          />
        </div>
      )}
    </section>
  );
}
