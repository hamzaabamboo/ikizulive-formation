import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import type { LoopMode } from "../components/MusicTimeline";
import type { MediaPosition } from "../lib/metronome";
import {
  getCurrentSegment,
  getEightCountRange,
  shiftEightCountRange,
  type LoopRange,
} from "../lib/musicGrid";
import { clampToRange, clipToRange, needsRestart, resolvePlayRange } from "../lib/playRange";
import type { VideoClock, VideoClockHandlers } from "../lib/videoClock";
import { useMetronome } from "./useMetronome";

const VOLUME_STORAGE_KEY = "ikizulive:volume";
const MUTED_STORAGE_KEY = "ikizulive:muted";
const DEFAULT_VOLUME = 0.35;
const HIDDEN_CHECK_MS = 250;

function readInitialVolume(): number {
  try {
    const raw = localStorage.getItem(VOLUME_STORAGE_KEY);
    if (raw === null) return DEFAULT_VOLUME;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1) return parsed;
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

interface PlaybackOptions {
  audio: AudioGrid;
  docDuration: number;
  trim?: [number, number];
  locked?: boolean;
}

export function usePlayback({ audio, docDuration, trim, locked = false }: PlaybackOptions) {
  const [clock, setClock] = useState<VideoClock | null>(null);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [rawTime, setRawTime] = useState(0);
  const [presentedTime, setPresentedTime] = useState<number | null>(null);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [volume, setVolume] = useState(readInitialVolume);
  const [muted, setMuted] = useState(readInitialMuted);
  const [loopMode, setLoopMode] = useState<LoopMode>("none");
  const [loopRange, setLoopRange] = useState<LoopRange | null>(null);
  const [stalled, setStalled] = useState(false);

  const clockRef = useRef<VideoClock | null>(null);
  const loopRangeRef = useRef<LoopRange | null>(null);
  loopRangeRef.current = loopMode !== "none" ? loopRange : null;
  const demoRef = useRef({ time: 0, wall: 0 });
  const isPlayingRef = useRef(false);
  isPlayingRef.current = isPlaying;

  const duration = Math.max(docDuration, mediaDuration, 0.1);
  const trimStart = trim?.[0];
  const trimEnd = trim?.[1];
  const range = useMemo(
    () => resolvePlayRange(trimStart === undefined || trimEnd === undefined ? undefined : [trimStart, trimEnd], duration),
    [duration, trimEnd, trimStart],
  );
  const currentTime = clampToRange(range, rawTime);

  const clockHandlers = useMemo<Omit<VideoClockHandlers, "onError">>(
    () => ({
      onPlayingChange: setIsPlaying,
      onEnded: () => setIsPlaying(false),
      onDuration: (d) => {
        if (Number.isFinite(d) && d > 0) setMediaDuration(d);
      },
    }),
    [],
  );

  const bindClock = useCallback((next: VideoClock | null) => {
    clockRef.current = next;
    setPresentedTime(null);
    setClock(next);
    if (!next || !isPlayingRef.current) return;
    next.seek(demoRef.current.time);
    next.play();
  }, []);

  useEffect(() => {
    clock?.setRate(playbackRate);
  }, [clock, playbackRate]);

  useEffect(() => {
    if (clock?.kind === "file" && clock.now() < range.start) clock.seek(range.start);
  }, [clock, range.start]);

  useEffect(() => {
    try {
      localStorage.setItem(VOLUME_STORAGE_KEY, String(volume));
      localStorage.setItem(MUTED_STORAGE_KEY, String(muted));
    } catch {
    }
    clock?.setVolume(volume);
    clock?.setMuted(muted);
  }, [clock, muted, volume]);

  useEffect(() => {
    if (!clock) {
      setStalled(false);
      return;
    }
    const follow = () => {
      const activeLoop = isPlaying ? loopRangeRef.current : null;
      const t = clock.now();
      if (clock.frameTime) setPresentedTime(clock.frameTime());
      if (activeLoop && t >= activeLoop.end) {
        clock.seek(activeLoop.start);
        setRawTime(activeLoop.start);
      } else {
        setRawTime((prev) => (Math.abs(prev - t) > 1e-3 ? t : prev));
        if (isPlaying && t >= range.end) {
          clock.pause();
          setIsPlaying(false);
        }
      }
      setStalled(clock.stalled());
    };
    let rafId = 0;
    const tick = () => {
      follow();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    const whileHidden = setInterval(() => {
      if (document.hidden) follow();
    }, HIDDEN_CHECK_MS);
    return () => {
      cancelAnimationFrame(rafId);
      clearInterval(whileHidden);
    };
  }, [clock, isPlaying, range]);

  useEffect(() => {
    if (clock || !isPlaying) return;
    let rafId = 0;
    let lastTs = performance.now();
    const tickDemo = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      setRawTime((prev) => {
        const next = clampToRange(range, prev) + dt * playbackRate;
        const activeLoop = loopRangeRef.current;
        if (activeLoop && next >= activeLoop.end) return activeLoop.start;
        return next >= range.end ? range.start : next;
      });
      rafId = requestAnimationFrame(tickDemo);
    };
    rafId = requestAnimationFrame(tickDemo);
    return () => cancelAnimationFrame(rafId);
  }, [clock, isPlaying, playbackRate, range]);

  demoRef.current = { time: currentTime, wall: performance.now() };
  const position = useCallback((): MediaPosition => {
    const demo = demoRef.current;
    return {
      time: clock ? clock.now() : demo.time + ((performance.now() - demo.wall) / 1000) * playbackRate,
      rate: playbackRate,
      running: !clock?.stalled(),
      limit: loopRangeRef.current?.end ?? range.end,
    };
  }, [clock, playbackRate, range]);

  const metronome = useMetronome({ audio, duration, active: isPlaying && !muted, volume, position });
  const { enabled: metronomeEnabled, prime: primeMetronome } = metronome;

  const togglePlay = useCallback(() => {
    if (metronomeEnabled) primeMetronome();
    if (!clock) {
      setIsPlaying((prev) => !prev);
      return;
    }
    if (isPlaying) {
      clock.pause();
      setIsPlaying(false);
      return;
    }
    if (needsRestart(range, clock.now())) {
      clock.seek(range.start);
      setRawTime(range.start);
    }
    clock.play();
    setIsPlaying(true);
  }, [clock, isPlaying, metronomeEnabled, primeMetronome, range]);

  const toggleMute = useCallback(() => setMuted((prev) => !prev), []);

  const changeVolume = useCallback((next: number) => {
    const clamped = Math.max(0, Math.min(1, next));
    setVolume(clamped);
    if (clamped > 0) setMuted(false);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(target.tagName)) return;
      if (e.code === "Space") {
        e.preventDefault();
        if (!locked) togglePlay();
      } else if (e.code === "KeyM") {
        e.preventDefault();
        toggleMute();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [locked, toggleMute, togglePlay]);

  const seek = useCallback(
    (t: number) => {
      const clamped = clampToRange(range, t);
      setRawTime(clamped);
      clock?.seek(clamped);
      if (clock) setStalled(clock.stalled());
    },
    [clock, range],
  );

  const selectSegment = useCallback(
    (seg: MusicSegment) => {
      seek(seg.start);
      if (loopMode === "section") {
        setLoopRange(clipToRange(range, { start: seg.start, end: seg.end }));
      }
    },
    [loopMode, range, seek],
  );

  const toggleLoopBar = useCallback(() => {
    if (loopMode === "bar") {
      setLoopMode("none");
      setLoopRange(null);
      return;
    }
    setLoopMode("bar");
    setLoopRange(clipToRange(range, getEightCountRange(audio, currentTime, duration, range)));
  }, [audio, currentTime, duration, loopMode, range]);

  const toggleLoopSection = useCallback(() => {
    if (loopMode === "section") {
      setLoopMode("none");
      setLoopRange(null);
      return;
    }
    const seg = getCurrentSegment(audio, currentTime) ?? audio.segments?.[0] ?? null;
    if (!seg) return;
    setLoopMode("section");
    setLoopRange(clipToRange(range, { start: seg.start, end: seg.end }));
  }, [audio, currentTime, loopMode, range]);

  const nudgeBar = useCallback(
    (deltaBars: number) => {
      const base =
        loopMode === "bar" && loopRange
          ? loopRange
          : getEightCountRange(audio, currentTime, duration, range);
      const nextRange = clipToRange(range, shiftEightCountRange(audio, base, deltaBars, duration, range));
      if (loopMode === "bar") setLoopRange(nextRange);
      seek(nextRange.start);
    },
    [audio, currentTime, duration, loopMode, loopRange, range, seek],
  );

  const clearLoop = useCallback(() => {
    setLoopMode("none");
    setLoopRange(null);
  }, []);

  const resetSource = useCallback((playing: boolean) => {
    setMediaDuration(0);
    setRawTime(0);
    setIsPlaying(playing);
  }, []);

  const getTime = useCallback(
    () => clampToRange(range, clockRef.current?.frameTime?.() ?? clockRef.current?.now() ?? 0),
    [range],
  );

  return {
    clock,
    clockRef,
    clockHandlers,
    bindClock,
    getTime,
    duration,
    range,
    isPlaying,
    stalled,
    currentTime,
    poseTime: clampToRange(range, presentedTime ?? currentTime),
    playbackRate,
    volume,
    muted,
    loopMode,
    loopRange,
    metronomeEnabled,
    setPlaybackRate,
    togglePlay,
    toggleMute,
    changeVolume,
    seek,
    selectSegment,
    toggleLoopBar,
    toggleLoopSection,
    nudgeBar,
    toggleMetronome: metronome.toggle,
    clearLoop,
    resetSource,
  };
}
