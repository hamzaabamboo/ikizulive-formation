import { useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  FlipHorizontal2,
  Pause,
  Play,
  SlidersHorizontal,
  Volume1,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";
import { getMusicGridState, getSegmentStyle, type LoopRange } from "../lib/musicGrid";
import type { PlayRange } from "../lib/playRange";
import { MusicTimeline, type LoopMode } from "./MusicTimeline";

interface TransportBarProps {
  loading: boolean;
  audio: AudioGrid;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  range: PlayRange;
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

const SPEED_OPTIONS = [0.5, 0.75, 1] as const;

function formatClock(sec: number, decimals: 0 | 2): string {
  const unit = 10 ** decimals;
  const ticks = Math.floor(Math.max(0, sec) * unit);
  const mins = Math.floor(ticks / (60 * unit));
  const rem = (ticks - mins * 60 * unit) / unit;
  return `${mins}:${rem.toFixed(decimals).padStart(decimals ? 5 : 2, "0")}`;
}

export function TransportBar({
  loading,
  audio,
  isPlaying,
  currentTime,
  duration,
  range,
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
    <section className="viewer-transport flex min-w-0 flex-col gap-3">
      {loading ? (
        <div
          role="status"
          aria-label="Loading timeline"
          className="min-h-[75px] w-full rounded-md border border-line bg-surface max-sm:min-h-[99px] pointer-coarse:min-h-[99px] shell:flex-1"
        />
      ) : (
        <MusicTimeline
          audio={audio}
          currentTime={currentTime}
          duration={duration}
          range={range}
          loopRange={loopRange}
          loopMode={loopMode}
          onSeek={onSeek}
          onSelectSegment={onSelectSegment}
        />
      )}

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex min-w-0 items-center gap-3 max-sm:basis-full">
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

          <div className="min-w-0 tabular-nums sm:w-44">
            <div className="flex flex-wrap items-baseline gap-x-1.5 whitespace-nowrap">
              <span className="text-base text-fg">{formatClock(loading ? 0 : currentTime - range.start, 2)}</span>
              <span className="text-sm text-mute">/ {loading ? "-:--" : formatClock(range.end - range.start, 0)}</span>
              {!loading && grid.bpm > 0 && <span className="text-sm text-mute sm:hidden">{grid.bpm} BPM</span>}
            </div>
            <div className="flex gap-2 whitespace-nowrap text-sm text-soft">
              {loading ? (
                "Loading song"
              ) : (
                <>
                  <span>Bar {grid.barNumber}</span>
                  <span>{grid.countIn8}/8</span>
                  {sectionLabel && <span>{sectionLabel}</span>}
                </>
              )}
            </div>
          </div>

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

        <div className={`transport-sound ${moreOpen ? "flex" : "hidden"} items-center gap-2 sm:ml-auto sm:flex`}>
          <button
            type="button"
            onClick={onToggleMetronome}
            aria-pressed={metronomeEnabled}
            title={grid.bpm > 0 ? `Click on every beat, ${grid.bpm} BPM` : "Click on every beat"}
            className="group btn btn-quiet px-2"
          >
            Metronome
            {grid.bpm > 0 && <span className="tabular-nums text-mute group-aria-pressed:text-soft">{grid.bpm}</span>}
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
              className="h-9 w-16 accent-fg max-sm:h-11 max-sm:w-24 pointer-coarse:h-11 pointer-coarse:w-24"
            />
          </div>
        </div>

        <div className="transport-tools flex flex-wrap items-center gap-2" data-more={moreOpen || undefined}>
          <div role="group" aria-label="Loop one bar" className="segment">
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

          <button
            type="button"
            onClick={onToggleLoopSection}
            disabled={loading || !hasSegments}
            aria-pressed={loopMode === "section"}
            className="btn btn-quiet px-2"
          >
            Loop section
          </button>

          <div role="group" aria-label="Playback speed" className="segment">
            {SPEED_OPTIONS.map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => onChangeRate(rate)}
                aria-pressed={Math.abs(playbackRate - rate) < 0.01}
                className={`btn btn-quiet px-2 tabular-nums ${rate === 1 ? "btn-option" : ""}`}
              >
                {rate}×
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onToggleMirror}
            aria-pressed={mirror}
            title="Flip the video, formation and 3D view left to right"
            className="btn btn-quiet px-2"
          >
            <FlipHorizontal2 className="h-4 w-4" aria-hidden="true" />
            Mirror
          </button>
        </div>
      </div>
    </section>
  );
}
