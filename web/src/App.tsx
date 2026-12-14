import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Box, Columns2, Compass, Download, FileJson, FolderOpen, RotateCcw, Upload } from "lucide-react";
import type {
  FormationDocument,
  Member,
  MusicSegment,
} from "@shared/schema/formation.ts";
import { type LoopMode } from "./components/MusicTimeline";
import { Stage3D } from "./components/Stage3D";
import { StageRadar } from "./components/StageRadar";
import { TrackAssignBar } from "./components/TrackAssignBar";
import { TransportBar } from "./components/TransportBar";
import { VideoPane } from "./components/VideoPane";
import { MemberCam } from "./components/MemberCam";
import { createDemoFormationDocument } from "./lib/demoFormation";
import {
  IKIZULIVE_ROSTER,
  applyTrackAssignment,
  collectTrackIds,
  collectTrailsByTrack,
  computeStageYBounds,
  debounceOcclusion,
  interpolateDancersAtTime,
} from "./lib/formationLookup";
import { MetronomeEngine } from "./lib/metronome";
import {
  getCurrentSegment,
  getEightCountRange,
  shiftEightCountRange,
  type LoopRange,
} from "./lib/musicGrid";

type DataSourceKind = "sample" | "local" | "demo";
type StageViewMode = "2d" | "3d" | "split";

const VOLUME_STORAGE_KEY = "ikizulive:volume";
const MUTED_STORAGE_KEY = "ikizulive:muted";
const DEFAULT_VOLUME = 0.35;

function readInitialVolume(): number {
  try {
    const raw = localStorage.getItem(VOLUME_STORAGE_KEY);
    if (raw === null) return DEFAULT_VOLUME;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1) {
      return parsed;
    }
  } catch {
  }
  return DEFAULT_VOLUME;
}

function readInitialMuted(): boolean {
  try {
    return localStorage.getItem(MUTED_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    cb: (now: DOMHighResTimeStamp, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function isFormationDocument(value: unknown): value is FormationDocument {
  if (!value || typeof value !== "object") return false;
  const v = value as Partial<FormationDocument>;
  return (
    Array.isArray(v.frames) &&
    typeof v.stage === "object" &&
    v.stage !== null &&
    typeof v.video === "object" &&
    v.video !== null
  );
}

export function App() {
  const [doc, setDoc] = useState<FormationDocument>(() =>
    createDemoFormationDocument(),
  );
  const [sourceKind, setSourceKind] = useState<DataSourceKind>("demo");
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [volume, setVolume] = useState<number>(readInitialVolume);
  const [muted, setMuted] = useState<boolean>(readInitialMuted);
  const [mirror, setMirror] = useState<boolean>(false);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [focusMemberId, setFocusMemberId] = useState<string | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [stageViewMode, setStageViewMode] = useState<StageViewMode>(() =>
    typeof window !== "undefined" && window.innerWidth < 1024 ? "3d" : "split",
  );
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loopMode, setLoopMode] = useState<LoopMode>("none");
  const [loopRange, setLoopRange] = useState<LoopRange | null>(null);
  const [metronomeEnabled, setMetronomeEnabled] = useState<boolean>(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const loopRangeRef = useRef<LoopRange | null>(null);
  loopRangeRef.current = loopMode !== "none" ? loopRange : null;
  const metronomeRef = useRef<MetronomeEngine | null>(null);
  if (!metronomeRef.current) {
    metronomeRef.current = new MetronomeEngine();
  }
  const prevPlayTimeRef = useRef<number>(0);
  const lastSeekStampRef = useRef<number>(0);

  const roster: Member[] = useMemo(
    () => (doc.roster && doc.roster.length > 0 ? doc.roster : IKIZULIVE_ROSTER),
    [doc.roster],
  );

  const memberById = useMemo(
    () => new Map(roster.map((m) => [m.id, m])),
    [roster],
  );

  const stageBounds = useMemo(() => computeStageYBounds(doc), [doc]);
  const trackIds = useMemo(() => collectTrackIds(doc), [doc]);

  const duration = useMemo(() => {
    const lastFrameT = doc.frames.length > 0 ? doc.frames[doc.frames.length - 1].t : 0;
    return Math.max(doc.video.duration_sec || 0, lastFrameT, videoDuration, 0.1);
  }, [doc.frames, doc.video.duration_sec, videoDuration]);

  useEffect(() => {
    let cancelled = false;

    const tryLoadSample = async () => {
      try {
        const [jsonRes, mp4Res] = await Promise.all([
          fetch("/sample/sample.formation.json"),
          fetch("/sample/sample.mp4", { method: "HEAD" }),
        ]);

        if (cancelled) return;

        const jsonType = jsonRes.headers.get("content-type") ?? "";
        const mp4Type = mp4Res.headers.get("content-type") ?? "";
        const hasValidJson = jsonRes.ok && !jsonType.includes("text/html");
        const hasValidMp4 = mp4Res.ok && !mp4Type.includes("text/html");

        if (hasValidJson) {
          const parsed: unknown = await jsonRes.json();
          if (!cancelled && isFormationDocument(parsed)) {
            setDoc(debounceOcclusion(parsed));
            setSourceKind("sample");
            setCurrentTime(0);
            if (hasValidMp4) {
              setVideoUrl("/sample/sample.mp4");
              setIsPlaying(false);
            }
          }
        }
      } catch {
      }
    };

    tryLoadSample();
    return () => {
      cancelled = true;
      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
      }
      metronomeRef.current?.dispose();
    };
  }, []);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.playbackRate = playbackRate;
    video.preservesPitch = true;
  }, [playbackRate, videoUrl]);

  useEffect(() => {
    try {
      localStorage.setItem(VOLUME_STORAGE_KEY, String(volume));
      localStorage.setItem(MUTED_STORAGE_KEY, String(muted));
    } catch {
    }
    const video = videoRef.current;
    if (!video) return;
    video.volume = volume;
    video.muted = muted;
  }, [muted, videoUrl, volume]);

  useEffect(() => {
    if (!isPlaying) return;

    const video = videoRef.current as VideoWithRVFC | null;
    if (videoUrl && video) {
      let rafId = 0;
      let rvfcId = 0;
      let stopped = false;

      if (typeof video.requestVideoFrameCallback === "function") {
        const onFrame = (
          _now: DOMHighResTimeStamp,
          metadata: { mediaTime: number },
        ) => {
          if (stopped) return;
          const rawT = Number.isFinite(metadata.mediaTime)
            ? metadata.mediaTime
            : video.currentTime;
          const activeLoop = loopRangeRef.current;
          if (activeLoop && rawT >= activeLoop.end) {
            video.currentTime = activeLoop.start;
            setCurrentTime(activeLoop.start);
          } else {
            setCurrentTime(rawT);
          }
          rvfcId = video.requestVideoFrameCallback!(onFrame);
        };
        rvfcId = video.requestVideoFrameCallback(onFrame);
        return () => {
          stopped = true;
          video.cancelVideoFrameCallback?.(rvfcId);
        };
      }

      const tick = () => {
        if (stopped) return;
        const activeLoop = loopRangeRef.current;
        const rawT = video.currentTime;
        if (activeLoop && rawT >= activeLoop.end) {
          video.currentTime = activeLoop.start;
          setCurrentTime(activeLoop.start);
        } else {
          setCurrentTime(rawT);
        }
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
      return () => {
        stopped = true;
        cancelAnimationFrame(rafId);
      };
    }

    let rafId = 0;
    let lastTs = performance.now();
    const tickDemo = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      setCurrentTime((prev) => {
        const next = prev + dt * playbackRate;
        const activeLoop = loopRangeRef.current;
        if (activeLoop && next >= activeLoop.end) {
          return activeLoop.start;
        }
        return next >= duration ? next % duration : next;
      });
      rafId = requestAnimationFrame(tickDemo);
    };
    rafId = requestAnimationFrame(tickDemo);
    return () => cancelAnimationFrame(rafId);
  }, [duration, isPlaying, playbackRate, videoUrl]);

  useEffect(() => {
    if (!isPlaying) {
      prevPlayTimeRef.current = currentTime;
      return;
    }

    const nowMs = performance.now();
    if (nowMs - lastSeekStampRef.current < 40) {
      prevPlayTimeRef.current = currentTime - 1e-4;
    }

    let prev = prevPlayTimeRef.current;
    if (currentTime < prev) {
      prev = currentTime - 1e-4;
      metronomeRef.current?.reset();
    }
    prevPlayTimeRef.current = currentTime;

    metronomeRef.current?.checkAndTrigger(
      prev,
      currentTime,
      doc.audio,
      duration,
      metronomeEnabled,
      muted,
      volume,
    );
  }, [currentTime, doc.audio, duration, isPlaying, metronomeEnabled, muted, volume]);

  const handleTogglePlay = useCallback(() => {
    if (metronomeEnabled) {
      metronomeRef.current?.prime();
    }
    const video = videoRef.current;
    if (videoUrl && video) {
      if (video.paused) {
        video.playbackRate = playbackRate;
        video.preservesPitch = true;
        video.volume = volume;
        video.muted = muted;
        prevPlayTimeRef.current = video.currentTime - 1e-4;
        void video.play();
        setIsPlaying(true);
      } else {
        video.pause();
        setIsPlaying(false);
      }
      return;
    }
    setIsPlaying((prev) => {
      if (!prev) {
        lastSeekStampRef.current = performance.now();
      }
      return !prev;
    });
  }, [metronomeEnabled, muted, playbackRate, videoUrl, volume]);

  const handleToggleMute = useCallback(() => {
    setMuted((prev) => !prev);
  }, []);

  const handleChangeVolume = useCallback((nextVolume: number) => {
    const clamped = Math.max(0, Math.min(1, nextVolume));
    setVolume(clamped);
    if (clamped > 0) {
      setMuted(false);
    }
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(target.tagName)
      ) {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.code === "KeyM") {
        e.preventDefault();
        handleToggleMute();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleToggleMute, handleTogglePlay]);

  const handleSeek = useCallback(
    (t: number) => {
      const clamped = Math.max(0, Math.min(duration, t));
      lastSeekStampRef.current = performance.now();
      prevPlayTimeRef.current = clamped;
      metronomeRef.current?.reset();
      setCurrentTime(clamped);
      const video = videoRef.current;
      if (videoUrl && video) {
        video.currentTime = clamped;
      }
    },
    [duration, videoUrl],
  );

  const handleSelectSegment = useCallback(
    (seg: MusicSegment) => {
      handleSeek(seg.start);
      if (loopMode === "section") {
        setLoopRange({
          start: seg.start,
          end: Math.min(duration, Math.max(seg.start + 0.1, seg.end)),
        });
      }
    },
    [duration, handleSeek, loopMode],
  );

  const handleToggleLoopBar = useCallback(() => {
    if (loopMode === "bar") {
      setLoopMode("none");
      setLoopRange(null);
      return;
    }
    const range = getEightCountRange(doc.audio, currentTime, duration);
    setLoopMode("bar");
    setLoopRange(range);
  }, [currentTime, doc.audio, duration, loopMode]);

  const handleToggleLoopSection = useCallback(() => {
    if (loopMode === "section") {
      setLoopMode("none");
      setLoopRange(null);
      return;
    }
    const seg =
      getCurrentSegment(doc.audio, currentTime) ?? doc.audio.segments?.[0] ?? null;
    if (!seg) return;
    setLoopMode("section");
    setLoopRange({
      start: seg.start,
      end: Math.min(duration, Math.max(seg.start + 0.1, seg.end)),
    });
  }, [currentTime, doc.audio, duration, loopMode]);

  const handleNudgeBar = useCallback(
    (deltaBars: number) => {
      const base =
        loopMode === "bar" && loopRange
          ? loopRange
          : getEightCountRange(doc.audio, currentTime, duration);
      const nextRange = shiftEightCountRange(
        doc.audio,
        base,
        deltaBars,
        duration,
      );
      if (loopMode === "bar") {
        setLoopRange(nextRange);
      }
      handleSeek(nextRange.start);
    },
    [currentTime, doc.audio, duration, handleSeek, loopMode, loopRange],
  );

  const handleToggleMetronome = useCallback(() => {
    setMetronomeEnabled((prev) => {
      const next = !prev;
      if (next) {
        metronomeRef.current?.prime();
      }
      return next;
    });
  }, []);

  const handleVideoFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    blobUrlRef.current = url;
    setVideoUrl(url);
    setSourceKind("local");
    setIsPlaying(false);
    setCurrentTime(0);
    setLoadError(null);
  };

  const handleJsonFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    try {
      const text = await file.text();
      const parsed: unknown = JSON.parse(text);
      if (!isFormationDocument(parsed)) {
        setLoadError("Invalid formation JSON: missing frames, stage, or video metadata.");
        return;
      }
      setDoc(debounceOcclusion(parsed));
      setSourceKind("local");
      setSelectedTrackId(null);
      setFocusMemberId(null);
      setLoopMode("none");
      setLoopRange(null);
      setLoadError(null);
      if (!videoUrl) {
        setCurrentTime(0);
      }
    } catch {
      setLoadError("Could not parse formation JSON file.");
    }
  };

  const handleResetDemo = () => {
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
    setVideoUrl(null);
    setVideoDuration(0);
    setDoc(createDemoFormationDocument());
    setSourceKind("demo");
    setCurrentTime(0);
    setIsPlaying(true);
    setSelectedTrackId(null);
    setFocusMemberId(null);
    setLoopMode("none");
    setLoopRange(null);
    setLoadError(null);
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(doc, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const baseName = doc.video.filename
      ? doc.video.filename.replace(/\.[^.]+$/, "")
      : "formation";
    a.href = url;
    a.download = `${baseName}.formation.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const dancers = useMemo(
    () => interpolateDancersAtTime(doc, currentTime),
    [doc, currentTime],
  );

  const trailsByTrack = useMemo(
    () => collectTrailsByTrack(doc, currentTime, 1.5),
    [doc, currentTime],
  );

  const stagePanelHeightClass =
    stageViewMode === "split"
      ? "h-[230px] lg:h-auto"
      : "h-[270px] sm:h-[340px] lg:h-auto";

  return (
    <div className="flex min-h-[100dvh] flex-col gap-2 overflow-x-hidden bg-[#07080d] p-2 text-zinc-100 sm:p-3 lg:h-screen lg:gap-2.5 lg:overflow-hidden">
      <header className="relative z-30 flex items-center justify-between gap-2 rounded-xl border border-white/10 bg-[#0c0e16] px-3 py-1.5 md:flex-wrap md:px-4 md:py-2.5">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <div className="flex shrink-0 items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-amber-300 shadow-[0_0_10px_#fae264] sm:h-2.5 sm:w-2.5" />
            <h1 className="text-xs font-bold tracking-wide text-white sm:text-sm">
              <span className="md:hidden">IKIZULIVE</span>
              <span className="hidden md:inline">IKIZULIVE FORMATION</span>
            </h1>
          </div>
          <span className="min-w-0 truncate rounded-md border border-white/10 bg-white/5 px-2 py-0.5 text-[11px] font-medium text-zinc-300">
            <span className="sm:hidden">
              {sourceKind === "sample"
                ? "Sample"
                : sourceKind === "local"
                  ? doc.video.title || "Local"
                  : "10-Demo"}
            </span>
            <span className="hidden sm:inline">
              {sourceKind === "sample"
                ? "Sample Loaded"
                : sourceKind === "local"
                  ? doc.video.title || "Local Project"
                  : "Synthetic 10-Member Demo"}
            </span>
          </span>
        </div>

        <input
          ref={videoInputRef}
          type="file"
          accept="video/mp4,video/*"
          onChange={handleVideoFileChange}
          className="hidden"
        />
        <input
          ref={jsonInputRef}
          type="file"
          accept=".json,application/json"
          onChange={handleJsonFileChange}
          className="hidden"
        />

        <div className="relative shrink-0 md:hidden">
          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            aria-expanded={mobileMenuOpen}
            aria-label="Files and Export menu"
            className="inline-flex min-h-[32px] items-center gap-1.5 rounded-lg border border-white/12 bg-[#121522] px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:border-white/30"
          >
            <FolderOpen className="h-3.5 w-3.5 text-amber-300" />
            <span>Files / Export</span>
          </button>

          {mobileMenuOpen && (
            <>
              <div
                className="fixed inset-0 z-30"
                onClick={() => setMobileMenuOpen(false)}
              />
              <div className="absolute right-0 top-full z-40 mt-1.5 flex w-56 flex-col gap-1 rounded-xl border border-white/15 bg-[#121522] p-1.5 shadow-2xl">
                <button
                  type="button"
                  onClick={() => {
                    setMobileMenuOpen(false);
                    videoInputRef.current?.click();
                  }}
                  className="inline-flex min-h-[38px] items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium text-zinc-200 transition hover:bg-white/10"
                >
                  <Upload className="h-3.5 w-3.5 text-sky-400" />
                  Load .mp4
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMobileMenuOpen(false);
                    jsonInputRef.current?.click();
                  }}
                  className="inline-flex min-h-[38px] items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium text-zinc-200 transition hover:bg-white/10"
                >
                  <FileJson className="h-3.5 w-3.5 text-emerald-400" />
                  Load .json
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMobileMenuOpen(false);
                    handleResetDemo();
                  }}
                  className="inline-flex min-h-[38px] items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium text-zinc-300 transition hover:bg-white/10"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Demo
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMobileMenuOpen(false);
                    handleDownloadJson();
                  }}
                  className="inline-flex min-h-[38px] items-center gap-2 rounded-lg bg-amber-300 px-3 py-2 text-left text-xs font-semibold text-zinc-950 transition hover:bg-amber-200"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download formation.json
                </button>
              </div>
            </>
          )}
        </div>

        <div className="hidden flex-wrap items-center gap-2 md:flex">
          <button
            type="button"
            onClick={() => videoInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-[#121522] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-white/30"
          >
            <Upload className="h-3.5 w-3.5 text-sky-400" />
            Load .mp4
          </button>

          <button
            type="button"
            onClick={() => jsonInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-[#121522] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-white/30"
          >
            <FileJson className="h-3.5 w-3.5 text-emerald-400" />
            Load .json
          </button>

          <button
            type="button"
            onClick={handleResetDemo}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:text-zinc-100"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Demo
          </button>

          <button
            type="button"
            onClick={handleDownloadJson}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-300 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-200"
          >
            <Download className="h-3.5 w-3.5" />
            Download formation.json
          </button>
        </div>
      </header>

      {loadError && (
        <div className="flex items-center justify-between rounded-lg border border-red-400/30 bg-red-500/10 px-3.5 py-2 text-xs text-red-200">
          <span>{loadError}</span>
          <button
            type="button"
            onClick={() => setLoadError(null)}
            className="text-red-300 underline"
          >
            Dismiss
          </button>
        </div>
      )}

      <main className="grid grid-cols-1 gap-2 lg:min-h-0 lg:flex-1 lg:grid-cols-2 lg:gap-2.5">
        <VideoPane
          videoRef={videoRef}
          videoUrl={videoUrl}
          doc={doc}
          dancers={dancers}
          memberById={memberById}
          focusMemberId={focusMemberId}
          selectedTrackId={selectedTrackId}
          mirror={mirror}
          showOverlay={showOverlay}
          onToggleOverlay={() => setShowOverlay((v) => !v)}
          onSelectTrack={(tid) => setSelectedTrackId(tid)}
          onPickVideoFile={() => videoInputRef.current?.click()}
          onVideoLoadedMetadata={() => {
            const v = videoRef.current;
            if (v) {
              v.volume = volume;
              v.muted = muted;
              if (Number.isFinite(v.duration)) {
                setVideoDuration(v.duration);
              }
            }
          }}
          onVideoEnded={() => setIsPlaying(false)}
        />

        <div className="flex flex-col gap-2 lg:min-h-0">
          <div className="flex items-center justify-between gap-2 rounded-xl border border-white/10 bg-[#0c0e16] px-2.5 py-1.5 sm:px-3">
            <span className="shrink-0 text-[11px] font-semibold tracking-wider text-zinc-400 uppercase">
              Stage View
            </span>
            <div className="flex shrink-0 items-center rounded-lg border border-white/10 bg-[#121522] p-0.5">
              {(
                [
                  { id: "2d", label: "2D Radar", shortLabel: "2D", icon: Compass },
                  { id: "3d", label: "3D Stage", shortLabel: "3D", icon: Box },
                  { id: "split", label: "Split 2D+3D", shortLabel: "Split", icon: Columns2 },
                ] as const
              ).map(({ id, label, shortLabel, icon: Icon }) => {
                const active = stageViewMode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setStageViewMode(id)}
                    className={`inline-flex shrink-0 items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition sm:gap-1.5 ${
                      active
                        ? "bg-white/15 text-white"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span className="sm:hidden">{shortLabel}</span>
                    <span className="hidden sm:inline">{label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div
            className={`grid gap-2 lg:min-h-0 lg:flex-1 ${
              stageViewMode === "split"
                ? "grid-cols-1 lg:grid-rows-[minmax(0,1.35fr)_minmax(0,1fr)]"
                : "grid-rows-1"
            }`}
          >
            {(stageViewMode === "3d" || stageViewMode === "split") && (
              <Stage3D
                doc={doc}
                stageBounds={stageBounds}
                dancers={dancers}
                timeSec={currentTime}
                trailsByTrack={trailsByTrack}
                memberById={memberById}
                focusMemberId={focusMemberId}
                selectedTrackId={selectedTrackId}
                mirror={mirror}
                onSelectTrack={setSelectedTrackId}
                className={stagePanelHeightClass}
              />
            )}

            {(stageViewMode === "2d" || stageViewMode === "split") && (
              <StageRadar
                doc={doc}
                stageBounds={stageBounds}
                dancers={dancers}
                trailsByTrack={trailsByTrack}
                memberById={memberById}
                focusMemberId={focusMemberId}
                selectedTrackId={selectedTrackId}
                mirror={mirror}
                onSelectTrack={setSelectedTrackId}
                className={stagePanelHeightClass}
              />
            )}
          </div>
        </div>
      </main>

      <TrackAssignBar
        doc={doc}
        roster={roster}
        trackIds={trackIds}
        activeTrackIds={dancers.map((d) => d.track_id)}
        selectedTrackId={selectedTrackId}
        onSelectTrack={setSelectedTrackId}
        onAssignMember={(tid, mid) =>
          setDoc((prev) => applyTrackAssignment(prev, tid, mid))
        }
      />

      <MemberCam
        videoRef={videoRef}
        doc={doc}
        roster={roster}
        focusMemberId={focusMemberId}
        mirror={mirror}
      />

      <TransportBar
        audio={doc.audio}
        isPlaying={isPlaying}
        currentTime={currentTime}
        duration={duration}
        playbackRate={playbackRate}
        volume={volume}
        muted={muted}
        mirror={mirror}
        metronomeEnabled={metronomeEnabled}
        loopMode={loopMode}
        loopRange={loopRange}
        roster={roster}
        focusMemberId={focusMemberId}
        onTogglePlay={handleTogglePlay}
        onSeek={handleSeek}
        onSelectSegment={handleSelectSegment}
        onToggleLoopBar={handleToggleLoopBar}
        onToggleLoopSection={handleToggleLoopSection}
        onNudgeBar={handleNudgeBar}
        onToggleMetronome={handleToggleMetronome}
        onChangeRate={setPlaybackRate}
        onChangeVolume={handleChangeVolume}
        onToggleMute={handleToggleMute}
        onToggleMirror={() => setMirror((v) => !v)}
        onToggleFocusMember={(id) =>
          setFocusMemberId((prev) => (prev === id ? null : id))
        }
      />
    </div>
  );
}

export default App;
