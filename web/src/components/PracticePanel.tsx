import { useEffect, useRef, useState } from "react";
import { Camera, CameraOff } from "lucide-react";
import type { PoseLandmarker } from "@mediapipe/tasks-vision";
import {
  COCO_SKELETON_EDGES,
  type DancerObservation,
  type FormationDocument,
  type Member,
} from "@shared/schema/formation.ts";
import { resolveMemberId } from "../lib/formationLookup";
import {
  cocoKeypointsToPoints,
  mediapipeToCoco,
  scorePoseMatch,
  type Point2,
} from "../lib/poseMatch";

interface PracticePanelProps {
  doc: FormationDocument;
  dancers: DancerObservation[];
  roster: Member[];
  focusMemberId: string | null;
  mirror: boolean;
}

type CameraState = "off" | "starting" | "on" | "error";

const MODEL_PATH = "/mediapipe/pose_landmarker_lite.task";
const WASM_PATH = "/mediapipe/wasm";
const SCORE_SMOOTHING = 0.15;

async function createLandmarker(): Promise<PoseLandmarker> {
  const { FilesetResolver, PoseLandmarker } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  return PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_PATH, delegate: "GPU" },
    runningMode: "VIDEO",
    numPoses: 1,
  });
}

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  points: (Point2 | null)[],
  color: string,
  toCanvas: (p: Point2) => Point2,
) {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  for (const [a, b] of COCO_SKELETON_EDGES) {
    const pa = points[a];
    const pb = points[b];
    if (!pa || !pb) continue;
    const [ax, ay] = toCanvas(pa);
    const [bx, by] = toCanvas(pb);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
  for (const p of points) {
    if (!p) continue;
    const [x, y] = toCanvas(p);
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function fitToBox(points: (Point2 | null)[], w: number, h: number, pad: number) {
  const valid = points.filter((p): p is Point2 => p !== null);
  if (valid.length === 0) return (p: Point2): Point2 => p;
  const xs = valid.map((p) => p[0]);
  const ys = valid.map((p) => p[1]);
  const minX = Math.min(...xs);
  const minY = Math.min(...ys);
  const spanX = Math.max(...xs) - minX || 1;
  const spanY = Math.max(...ys) - minY || 1;
  const s = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
  const ox = (w - spanX * s) / 2;
  const oy = (h - spanY * s) / 2;
  return (p: Point2): Point2 => [ox + (p[0] - minX) * s, oy + (p[1] - minY) * s];
}

export function PracticePanel({ doc, dancers, roster, focusMemberId, mirror }: PracticePanelProps) {
  const camRef = useRef<HTMLVideoElement>(null);
  const userCanvasRef = useRef<HTMLCanvasElement>(null);
  const targetCanvasRef = useRef<HTMLCanvasElement>(null);
  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const targetRef = useRef<(Point2 | null)[] | null>(null);
  const smoothedRef = useRef<number | null>(null);
  const [state, setState] = useState<CameraState>("off");
  const [error, setError] = useState<string | null>(null);
  const [score, setScore] = useState<number | null>(null);

  const member = roster.find((m) => m.id === focusMemberId) ?? null;
  const target = member
    ? dancers.find((d) => resolveMemberId(d, doc.track_member_map) === member.id && !d.occluded)
    : undefined;

  const width = doc.video.width || 1920;
  const height = doc.video.height || 1080;
  targetRef.current = target
    ? cocoKeypointsToPoints(target.keypoints).map((p) =>
        p ? ([mirror ? 1 - p[0] / width : p[0] / width, p[1] / height] as Point2) : null,
      )
    : null;

  useEffect(() => {
    const canvas = targetCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const pts = targetRef.current;
    if (!pts || !member) return;
    drawSkeleton(ctx, pts, member.color, fitToBox(pts, canvas.width, canvas.height, 16));
  });

  const stop = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    smoothedRef.current = null;
    setScore(null);
    setState("off");
  };

  const start = async () => {
    setState("starting");
    setError(null);
    try {
      landmarkerRef.current ??= await createLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      streamRef.current = stream;
      if (camRef.current) {
        camRef.current.srcObject = stream;
        await camRef.current.play();
      }
      setState("on");
    } catch (e) {
      stop();
      setState("error");
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    if (state !== "on") return;
    let raf = 0;
    let lastVideoTime = -1;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const cam = camRef.current;
      const canvas = userCanvasRef.current;
      const landmarker = landmarkerRef.current;
      const ctx = canvas?.getContext("2d");
      if (!cam || !canvas || !landmarker || !ctx || cam.readyState < 2) return;
      if (cam.currentTime === lastVideoTime) return;
      lastVideoTime = cam.currentTime;
      const result = landmarker.detectForVideo(cam, performance.now());
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const lms = result.landmarks[0];
      if (!lms) return;
      const user = mediapipeToCoco(lms, { flipX: true, swapSides: !mirror });
      const drawn = mediapipeToCoco(lms, { flipX: true, swapSides: false });
      drawSkeleton(ctx, drawn, "#e2e8f0", (p) => [p[0] * canvas.width, p[1] * canvas.height]);
      const targetPts = targetRef.current;
      const match = targetPts ? scorePoseMatch(user, targetPts) : null;
      if (!match) return;
      const prev = smoothedRef.current;
      const next = prev === null ? match.score : prev + (match.score - prev) * SCORE_SMOOTHING;
      smoothedRef.current = next;
      setScore(Math.round(next));
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [state, mirror]);

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  const scoreColor =
    score === null ? "text-zinc-500" : score >= 85 ? "text-emerald-300" : score >= 65 ? "text-amber-300" : "text-rose-300";

  return (
    <section className="rounded-xl border border-white/10 bg-[#0c0e16] px-3 py-2.5 sm:px-3.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-sky-400" />
          <span className="text-xs font-semibold tracking-wider text-zinc-200 uppercase">Practice</span>
          <span className="text-xs text-zinc-500">
            {member ? `Matching ${member.short_name}` : "Pick a member in Focus to match"}
          </span>
        </div>
        <button
          type="button"
          onClick={state === "on" ? stop : start}
          disabled={state === "starting"}
          className="inline-flex items-center gap-1.5 rounded-md border border-white/10 bg-white/5 px-2.5 py-1 text-xs font-medium text-zinc-200 hover:bg-white/10 disabled:opacity-50"
        >
          {state === "on" ? <CameraOff className="h-3.5 w-3.5" /> : <Camera className="h-3.5 w-3.5" />}
          {state === "on" ? "Stop camera" : state === "starting" ? "Starting…" : "Start camera"}
        </button>
      </div>
      {error && <p className="mt-2 text-xs text-rose-300">Camera unavailable: {error}</p>}
      <div className={`mt-2 grid grid-cols-1 gap-2 sm:grid-cols-[1fr_1fr_auto] ${state === "on" ? "" : "hidden"}`}>
        <div className="relative aspect-[4/3] overflow-hidden rounded-lg bg-black">
          <video ref={camRef} muted playsInline className="h-full w-full -scale-x-100 object-cover" />
          <canvas ref={userCanvasRef} width={640} height={480} className="absolute inset-0 h-full w-full" />
          <span className="absolute top-1.5 left-2 text-[10px] font-semibold text-zinc-300 uppercase">You</span>
        </div>
        <div className="relative aspect-[4/3] overflow-hidden rounded-lg bg-[#06070b]">
          <canvas ref={targetCanvasRef} width={640} height={480} className="h-full w-full" />
          <span className="absolute top-1.5 left-2 text-[10px] font-semibold text-zinc-300 uppercase">
            {member ? member.short_name : "No member"}
          </span>
          {member && !target && (
            <span className="absolute inset-0 grid place-items-center text-xs text-zinc-500">Hidden in this frame</span>
          )}
        </div>
        <div className="flex min-w-24 flex-col items-center justify-center rounded-lg bg-white/5 px-3 py-2">
          <span className="text-[10px] text-zinc-500 uppercase">Match</span>
          <span className={`text-3xl font-bold tabular-nums ${scoreColor}`}>{score ?? "--"}</span>
        </div>
      </div>
    </section>
  );
}
