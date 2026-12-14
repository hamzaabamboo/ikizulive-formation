import { useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Ellipsis,
  FlipHorizontal2,
  Pause,
  Play,
  Repeat,
  Volume1,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import { getMusicGridState, getSegmentStyle, type LoopRange } from "../lib/musicGrid";
import { MusicTimeline, type LoopMode } from "./MusicTimeline";

interface TransportBarProps {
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

const BUTTON = "inline-flex h-8 items-center justify-center gap-1.5 rounded-md px-3 text-xs transition";
const idle = "bg-raised text-fg hover:bg-line";
const on = "bg-raised text-accent ring-1 ring-accent/60";

function formatTimecode(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const centis = Math.floor((rem - whole) * 100);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(centis).padStart(2, "0")}`;
}

export function TransportBar({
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
  const secondary = `${moreOpen ? "flex" : "hidden"} md:flex`;

  return (
    <section className="flex flex-col gap-3">
      <MusicTimeline
        audio={audio}
        currentTime={currentTime}
        duration={duration}
        loopRange={loopRange}
        loopMode={loopMode}
        onSeek={onSeek}
        onSelectSegment={onSelectSegment}
      />

      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <button
          type="button"
          onClick={onTogglePlay}
          aria-label={isPlaying ? "Pause" : "Play"}
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-fg text-ink transition hover:bg-white"
        >
          {isPlaying ? (
            <Pause className="h-4 w-4 fill-current" />
          ) : (
            <Play className="h-4 w-4 translate-x-0.5 fill-current" />
          )}
        </button>

        <div className="flex items-baseline gap-1.5 tabular-nums">
          <span className="text-sm text-fg">{formatTimecode(currentTime)}</span>
          <span className="text-xs text-mute">/ {formatTimecode(duration)}</span>
        </div>

        <span className="min-w-0 truncate text-xs text-mute tabular-nums">
          Bar {grid.barNumber} · {grid.countIn8}/8{sectionLabel ? ` · ${sectionLabel}` : ""}
          {grid.bpm > 0 ? ` · ${grid.bpm} BPM` : ""}
        </span>

        <div className="ml-auto flex items-center gap-2 md:hidden">
          <button
            type="button"
            onClick={() => setMoreOpen((v) => !v)}
            aria-expanded={moreOpen}
            aria-label="More controls"
            className={`${BUTTON} w-8 px-0 ${moreOpen ? on : idle}`}
          >
            <Ellipsis className="h-4 w-4" />
          </button>
        </div>

        <div className="flex w-full flex-wrap items-center gap-2 md:ml-auto md:w-auto md:flex-nowrap">
          <div className="flex items-center rounded-md bg-raised">
            <button
              type="button"
              onClick={() => onNudgeBar(-1)}
              aria-label="Previous 8-count bar"
              title="Previous 8-count bar"
              className="inline-flex h-8 w-7 items-center justify-center text-mute hover:text-fg"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onToggleLoopBar}
              aria-pressed={loopMode === "bar"}
              className={`inline-flex h-8 items-center gap-1.5 whitespace-nowrap px-1.5 text-xs ${
                loopMode === "bar" ? "text-accent" : "text-fg"
              }`}
            >
              <Repeat className="h-3 w-3" />
              Loop 8
            </button>
            <button
              type="button"
              onClick={() => onNudgeBar(1)}
              aria-label="Next 8-count bar"
              title="Next 8-count bar"
              className="inline-flex h-8 w-7 items-center justify-center text-mute hover:text-fg"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center rounded-md bg-raised p-0.5">
            {SPEED_OPTIONS.map((rate) => {
              const active = Math.abs(playbackRate - rate) < 0.01;
              return (
                <button
                  key={rate}
                  type="button"
                  onClick={() => onChangeRate(rate)}
                  aria-pressed={active}
                  className={`h-7 rounded px-2.5 text-xs tabular-nums transition ${
                    active ? "bg-fg text-ink" : "text-mute hover:text-fg"
                  }`}
                >
                  {rate === 1 ? "1.0×" : `${rate}×`}
                </button>
              );
            })}
          </div>

          <div className={`${secondary} flex-wrap items-center gap-2 md:flex-nowrap`}>
            <button
              type="button"
              onClick={onToggleLoopSection}
              disabled={!hasSegments}
              aria-pressed={loopMode === "section"}
              className={`${BUTTON} whitespace-nowrap disabled:opacity-40 ${loopMode === "section" ? on : idle}`}
            >
              <Repeat className="h-3 w-3" />
              Loop section
            </button>

            <button
              type="button"
              onClick={onToggleMetronome}
              aria-pressed={metronomeEnabled}
              title="Toggle beat metronome"
              className={`${BUTTON} ${metronomeEnabled ? on : idle}`}
            >
              Metronome
            </button>

            <button
              type="button"
              onClick={onToggleMirror}
              aria-pressed={mirror}
              className={`${BUTTON} ${mirror ? on : idle}`}
            >
              <FlipHorizontal2 className="h-3.5 w-3.5" />
              Mirror
            </button>

            <div className="flex items-center gap-1.5 rounded-md bg-raised pl-1 pr-3">
              <button
                type="button"
                onClick={onToggleMute}
                aria-label={isSilent ? "Unmute audio" : "Mute audio"}
                title="Toggle mute (M)"
                className="inline-flex h-8 w-7 items-center justify-center text-fg"
              >
                <VolumeIcon className="h-3.5 w-3.5" />
              </button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={displayVolume}
                onChange={(e) => onChangeVolume(parseFloat(e.target.value))}
                aria-label="Audio volume"
                className="h-1 w-24 cursor-pointer appearance-none rounded-full bg-line accent-fg"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
