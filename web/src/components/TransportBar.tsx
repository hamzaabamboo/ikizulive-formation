import { useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  FlipHorizontal2,
  Pause,
  Play,
  Repeat,
  Repeat1,
  SlidersHorizontal,
  Volume1,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import { getMusicGridState, getSegmentStyle, type LoopRange } from "../lib/musicGrid";
import { MusicTimeline, type LoopMode } from "./MusicTimeline";

interface TransportBarProps {
  loading: boolean;
  audio: AudioGrid;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  playbackRate: number;
  volume: number;
  muted: boolean;
  mirror: boolean;
  metronomeEnabled: boolean;
  loopMode: LoopMode;
  loopRange: LoopRange | null;
  onTogglePlay: () => void;
  onSeek: (t: number) => void;
  onSelectSegment: (segment: MusicSegment) => void;
  onToggleLoopBar: () => void;
  onToggleLoopSection: () => void;
  onNudgeBar: (deltaBars: number) => void;
  onToggleMetronome: () => void;
  onChangeRate: (rate: number) => void;
  onChangeVolume: (volume: number) => void;
  onToggleMute: () => void;
  onToggleMirror: () => void;
}

const SPEED_OPTIONS = [0.5, 0.75, 1.0] as const;

function formatTimecode(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const centis = Math.floor((rem - whole) * 100);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(centis).padStart(2, "0")}`;
}

export function TransportBar({
  loading,
  audio,
  isPlaying,
  currentTime,
  duration,
  playbackRate,
  volume,
  muted,
  mirror,
  metronomeEnabled,
  loopMode,
  loopRange,
  onTogglePlay,
  onSeek,
  onSelectSegment,
  onToggleLoopBar,
  onToggleLoopSection,
  onNudgeBar,
  onToggleMetronome,
  onChangeRate,
  onChangeVolume,
  onToggleMute,
  onToggleMirror,
}: TransportBarProps) {
  const [moreOpen, setMoreOpen] = useState(false);
  const displayVolume = muted ? 0 : volume;
  const isSilent = muted || volume <= 0.001;
  const VolumeIcon = isSilent ? VolumeX : volume <= 0.5 ? Volume1 : Volume2;

  const grid = getMusicGridState(audio, currentTime, duration);
  const sectionLabel = grid.currentSegment ? getSegmentStyle(grid.currentSegment.label).displayLabel : null;
  const hasSegments = (audio.segments?.length ?? 0) > 0;

  return (
    <section className="flex flex-col gap-3">
      {loading ? (
        <div
          role="status"
          aria-label="Loading timeline"
          className="h-[75px] w-full rounded-md border border-line bg-surface max-sm:h-[99px] pointer-coarse:h-[99px]"
        />
      ) : (
        <MusicTimeline
          audio={audio}
          currentTime={currentTime}
          duration={duration}
          loopRange={loopRange}
          loopMode={loopMode}
          onSeek={onSeek}
          onSelectSegment={onSelectSegment}
        />
      )}

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <button
          type="button"
          onClick={onTogglePlay}
          disabled={loading}
          aria-label={isPlaying ? "Pause" : "Play"}
          className="btn btn-play shrink-0"
        >
          {isPlaying ? (
            <Pause className="h-5 w-5 fill-current" aria-hidden="true" />
          ) : (
            <Play className="h-5 w-5 translate-x-0.5 fill-current" aria-hidden="true" />
          )}
        </button>

        <div className="flex items-baseline gap-1.5 tabular-nums">
          <span className="text-base text-fg">{formatTimecode(loading ? 0 : currentTime)}</span>
          <span className="text-sm text-mute">/ {loading ? "--:--.--" : formatTimecode(duration)}</span>
        </div>

        <span className="order-last min-w-0 basis-full text-sm text-soft tabular-nums sm:order-none sm:flex-1 sm:basis-auto">
          {loading
            ? "Loading song"
            : `Bar ${grid.barNumber} · ${grid.countIn8}/8${sectionLabel ? ` · ${sectionLabel}` : ""}${grid.bpm > 0 ? ` · ${grid.bpm} BPM` : ""}`}
        </span>

        <button
          type="button"
          onClick={() => setMoreOpen((v) => !v)}
          aria-expanded={moreOpen}
          className="btn btn-quiet ml-auto sm:hidden"
        >
          <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
          More
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Loop one bar" className="flex items-center rounded-md border border-edge">
          <button
            type="button"
            onClick={() => onNudgeBar(-1)}
            aria-label="Previous 8-count bar"
            title="Previous 8-count bar"
            className="btn btn-quiet px-1.5"
          >
            <ChevronLeft className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onToggleLoopBar}
            aria-pressed={loopMode === "bar"}
            className="btn btn-quiet px-2"
          >
            <Repeat1 className="h-4 w-4" aria-hidden="true" />
            Loop 8
          </button>
          <button
            type="button"
            onClick={() => onNudgeBar(1)}
            aria-label="Next 8-count bar"
            title="Next 8-count bar"
            className="btn btn-quiet px-1.5"
          >
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div role="group" aria-label="Playback speed" className="flex items-center rounded-md border border-edge">
          {SPEED_OPTIONS.map((rate) => (
            <button
              key={rate}
              type="button"
              onClick={() => onChangeRate(rate)}
              aria-pressed={Math.abs(playbackRate - rate) < 0.01}
              className="btn btn-quiet px-2.5 tabular-nums"
            >
              {rate === 1 ? "1.0×" : `${rate}×`}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={onToggleLoopSection}
          disabled={loading || !hasSegments}
          aria-pressed={loopMode === "section"}
          className="btn btn-secondary"
        >
          <Repeat className="h-4 w-4" aria-hidden="true" />
          Loop section
        </button>

        <button
          type="button"
          onClick={onToggleMirror}
          aria-pressed={mirror}
          title="Flip the video, formation and 3D view left to right"
          className="btn btn-secondary"
        >
          <FlipHorizontal2 className="h-4 w-4" aria-hidden="true" />
          Mirror
        </button>

        <div className={`${moreOpen ? "flex" : "hidden"} flex-wrap items-center gap-1 sm:ml-auto sm:flex`}>
          <button
            type="button"
            onClick={onToggleMetronome}
            aria-pressed={metronomeEnabled}
            title="Toggle beat metronome"
            className="btn btn-quiet"
          >
            Metronome
          </button>

          <div className="flex items-center">
            <button
              type="button"
              onClick={onToggleMute}
              aria-label={isSilent ? "Unmute audio" : "Mute audio"}
              title="Toggle mute (M)"
              className="btn btn-quiet px-2"
            >
              <VolumeIcon className="h-4 w-4" aria-hidden="true" />
            </button>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={displayVolume}
              onChange={(e) => onChangeVolume(parseFloat(e.target.value))}
              aria-label="Audio volume"
              className="h-9 w-24 accent-fg pointer-coarse:h-11 max-sm:h-11"
            />
          </div>
        </div>
      </div>
    </section>
  );
}
