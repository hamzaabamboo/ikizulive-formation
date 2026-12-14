import {
  ChevronLeft,
  ChevronRight,
  FlipHorizontal2,
  Pause,
  Play,
  Repeat,
  Sparkles,
  Volume1,
  Volume2,
  VolumeX,
} from "lucide-react";
import type {
  AudioGrid,
  Member,
  MusicSegment,
} from "@shared/schema/formation.ts";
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
  roster: Member[];
  focusMemberId: string | null;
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
  onToggleFocusMember: (memberId: string) => void;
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
  roster,
  focusMemberId,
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
  onToggleFocusMember,
}: TransportBarProps) {
  const displayVolume = muted ? 0 : volume;
  const volumePct = Math.round(displayVolume * 100);
  const VolumeIcon =
    muted || volume <= 0.001
      ? VolumeX
      : volume <= 0.5
        ? Volume1
        : Volume2;

  const grid = getMusicGridState(audio, currentTime, duration);
  const segmentStyle = grid.currentSegment
    ? getSegmentStyle(grid.currentSegment.label)
    : null;
  const hasSegments = (audio.segments?.length ?? 0) > 0;

  return (
    <section className="flex flex-col gap-2 rounded-xl border border-white/10 bg-[#0c0e16] px-2.5 py-2 sm:px-3.5 sm:py-2.5">
      <MusicTimeline
        audio={audio}
        currentTime={currentTime}
        duration={duration}
        loopRange={loopRange}
        loopMode={loopMode}
        onSeek={onSeek}
        onSelectSegment={onSelectSegment}
      />

      <div className="flex flex-col gap-2 lg:flex-row lg:flex-wrap lg:items-center">
        <div className="order-1 flex min-w-0 items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={onTogglePlay}
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-950 transition hover:bg-white lg:h-8 lg:w-8"
            aria-label={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? (
              <Pause className="h-4 w-4 fill-current" />
            ) : (
              <Play className="h-4 w-4 translate-x-0.5 fill-current" />
            )}
          </button>

          <div className="flex shrink-0 items-center gap-1 rounded-lg border border-white/10 bg-[#121522] px-2 py-1.5 sm:gap-1.5 sm:px-2.5 lg:py-1">
            <span className="tabular-nums text-[11px] font-medium text-zinc-100 sm:text-xs">
              {formatTimecode(currentTime)}
            </span>
            <span className="hidden text-[11px] text-zinc-600 sm:inline sm:text-xs">/</span>
            <span className="hidden tabular-nums text-[11px] text-zinc-400 sm:inline sm:text-xs">
              {formatTimecode(duration)}
            </span>
          </div>

          <div className="inline-flex min-w-0 flex-1 items-center justify-between gap-1.5 rounded-lg border border-white/14 bg-[#101423] px-2 py-1.5 font-mono text-[11px] sm:flex-initial sm:justify-start sm:gap-2 sm:px-2.5 sm:text-xs lg:py-1">
            <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
              <span
                className={`h-2 w-2 shrink-0 rounded-full transition-transform ${
                  grid.isDownbeat
                    ? "scale-125 bg-amber-300 shadow-[0_0_8px_#fbbf24]"
                    : "bg-sky-400/70"
                }`}
              />
              <span className="whitespace-nowrap tabular-nums font-bold tracking-tight text-white">
                <span className="sm:hidden">
                  BAR {grid.barNumber} · {grid.countIn8}/8
                </span>
                <span className="hidden sm:inline">
                  BAR {grid.barNumber} · COUNT {grid.countIn8}/8
                </span>
              </span>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {segmentStyle && (
                <span
                  style={{
                    backgroundColor: segmentStyle.pillActiveBg,
                    borderColor: segmentStyle.pillActiveBorder,
                    color: segmentStyle.pillText,
                  }}
                  className="rounded border px-1.5 py-0.5 font-sans text-[10px] font-bold tracking-wider uppercase"
                >
                  {segmentStyle.displayLabel}
                </span>
              )}
              {grid.bpm > 0 && (
                <span className="hidden tabular-nums text-[11px] font-medium text-zinc-400 sm:inline">
                  {grid.bpm} BPM
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="order-3 flex items-center gap-1.5 sm:gap-2 lg:order-2">
          <div className="flex min-h-[36px] shrink-0 items-center rounded-lg border border-white/10 bg-[#121522] p-0.5 lg:min-h-0">
            <button
              type="button"
              onClick={() => onNudgeBar(-1)}
              aria-label="Previous 8-count bar"
              title="Previous 8-count bar"
              className="inline-flex h-8 w-7 shrink-0 items-center justify-center rounded-md text-zinc-400 transition hover:bg-white/10 hover:text-white lg:h-6 lg:w-6"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onToggleLoopBar}
              className={`inline-flex min-h-[30px] shrink-0 items-center gap-1 whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium transition lg:min-h-0 ${
                loopMode === "bar"
                  ? "bg-amber-300/20 text-amber-200"
                  : "text-zinc-300 hover:bg-white/8 hover:text-white"
              }`}
            >
              <Repeat className="h-3 w-3 shrink-0" />
              <span className="sm:hidden">Loop 8</span>
              <span className="hidden sm:inline">Loop 8-Count</span>
            </button>
            <button
              type="button"
              onClick={() => onNudgeBar(1)}
              aria-label="Next 8-count bar"
              title="Next 8-count bar"
              className="inline-flex h-8 w-7 shrink-0 items-center justify-center rounded-md text-zinc-400 transition hover:bg-white/10 hover:text-white lg:h-6 lg:w-6"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <button
            type="button"
            onClick={onToggleLoopSection}
            disabled={!hasSegments}
            className={`inline-flex min-h-[36px] flex-1 items-center justify-center gap-1 whitespace-nowrap rounded-lg border px-2 py-1 text-[11px] font-medium transition sm:flex-initial sm:gap-1.5 sm:px-2.5 lg:min-h-0 ${
              !hasSegments
                ? "cursor-not-allowed border-white/6 bg-[#10131e] text-zinc-600"
                : loopMode === "section"
                  ? "border-cyan-400/50 bg-cyan-400/15 text-cyan-200"
                  : "border-white/10 bg-[#121522] text-zinc-300 hover:border-white/25"
            }`}
          >
            <Repeat className="h-3 w-3 shrink-0" />
            <span className="sm:hidden">Loop Sec</span>
            <span className="hidden sm:inline">Loop Section</span>
          </button>

          <button
            type="button"
            onClick={onToggleMetronome}
            aria-pressed={metronomeEnabled}
            title="Toggle Web Audio beat metronome"
            className={`inline-flex min-h-[36px] flex-1 items-center justify-center gap-1 whitespace-nowrap rounded-lg border px-2 py-1 text-[11px] font-medium transition sm:flex-initial sm:gap-1.5 sm:px-2.5 lg:min-h-0 ${
              metronomeEnabled
                ? "border-emerald-400/50 bg-emerald-400/15 text-emerald-200"
                : "border-white/10 bg-[#121522] text-zinc-300 hover:border-white/25"
            }`}
          >
            <svg
              viewBox="0 0 16 16"
              className="h-3.5 w-3.5 shrink-0"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M5 13.5h6L9.6 2.5H6.4L5 13.5Z" />
              <path d="M8 10.5 11.5 5" />
            </svg>
            <span className="sm:hidden">Click</span>
            <span className="hidden sm:inline">Metronome</span>
            {metronomeEnabled && (
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            )}
          </button>
        </div>

        <div className="order-2 flex flex-wrap items-center gap-1.5 sm:gap-2 lg:order-3 lg:ml-auto">
          <div className="flex min-h-[36px] flex-1 items-center rounded-lg border border-white/10 bg-[#121522] p-0.5 sm:flex-initial lg:min-h-0">
            {SPEED_OPTIONS.map((rate) => {
              const active = Math.abs(playbackRate - rate) < 0.01;
              return (
                <button
                  key={rate}
                  type="button"
                  onClick={() => onChangeRate(rate)}
                  className={`flex-1 tabular-nums rounded-md px-2 py-1.5 text-xs font-medium transition sm:flex-initial lg:py-1 ${
                    active
                      ? "bg-white/15 text-white"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {rate === 1 ? "1.0x" : `${rate}x`}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onToggleMirror}
            className={`inline-flex min-h-[36px] items-center justify-center gap-1.5 rounded-lg border px-3 py-1 text-xs font-medium transition sm:px-2.5 lg:order-3 lg:min-h-0 ${
              mirror
                ? "border-amber-300/50 bg-amber-300/15 text-amber-200"
                : "border-white/10 bg-[#121522] text-zinc-300 hover:border-white/25"
            }`}
          >
            <FlipHorizontal2 className="h-3.5 w-3.5" />
            Mirror
          </button>

          <div className="flex min-h-[36px] min-w-[200px] flex-1 items-center gap-1.5 rounded-lg border border-white/10 bg-[#121522] px-2 py-1 sm:min-w-0 lg:order-2 lg:min-h-0 lg:flex-initial">
            <button
              type="button"
              onClick={onToggleMute}
              aria-label={muted || volume <= 0.001 ? "Unmute audio" : "Mute audio"}
              title="Toggle mute (M)"
              className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded transition lg:h-6 lg:w-6 ${
                muted || volume <= 0.001
                  ? "text-zinc-500 hover:text-zinc-200"
                  : "text-zinc-200 hover:bg-white/10"
              }`}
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
              className="h-2 min-w-[110px] flex-1 cursor-pointer appearance-none rounded-full bg-white/15 accent-amber-300 lg:h-1.5 lg:w-20 lg:min-w-0 lg:flex-initial"
            />
            <span className="w-8 shrink-0 text-right tabular-nums text-[11px] font-medium text-zinc-400">
              {volumePct}%
            </span>
          </div>
        </div>
      </div>

      <div className="no-scrollbar flex flex-nowrap items-center gap-1.5 overflow-x-auto border-t border-white/8 pt-2 md:flex-wrap md:overflow-visible">
        <div className="mr-1 flex shrink-0 items-center gap-1.5 text-[11px] font-semibold tracking-wider text-zinc-400 uppercase">
          <Sparkles className="h-3.5 w-3.5 text-amber-300" />
          Focus
        </div>

        {roster.map((member) => {
          const isFocused = focusMemberId === member.id;
          const isDimmed = focusMemberId !== null && !isFocused;
          return (
            <button
              key={member.id}
              type="button"
              onClick={() => onToggleFocusMember(member.id)}
              style={
                isFocused
                  ? {
                      borderColor: member.color,
                      boxShadow: `0 0 12px -2px ${member.color}`,
                    }
                  : undefined
              }
              className={`inline-flex min-h-[34px] shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition md:min-h-0 md:py-0.5 ${
                isFocused
                  ? "bg-white/14 text-white"
                  : isDimmed
                    ? "border-white/8 bg-[#10131e] text-zinc-500 opacity-55 hover:opacity-90"
                    : "border-white/12 bg-[#121522] text-zinc-200 hover:border-white/30"
              }`}
            >
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: member.color }}
              />
              <span>{member.short_name}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
