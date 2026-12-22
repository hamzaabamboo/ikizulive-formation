import type { AudioGrid, MusicSegment } from "@shared/schema/formation.ts";

export interface LoopRange {
  start: number;
  end: number;
}

export interface SegmentStyle {
  accent: string;
  bandFill: string;
  bandBorder: string;
  pillActiveBg: string;
  pillActiveBorder: string;
  pillText: string;
  displayLabel: string;
}

export interface EightCountBar {
  index: number;
  start: number;
  end: number;
}

export interface MusicGridState {
  barNumber: number;
  countIn8: number;
  isDownbeat: boolean;
  currentSegment: MusicSegment | null;
  bpm: number;
}

function formatSegmentLabel(label: string): string {
  const trimmed = label.trim();
  if (!trimmed) return "Section";
  return trimmed
    .split(/([\s\-_]+)/)
    .map((part) => {
      if (/^[\s\-_]+$/.test(part)) return part === "_" ? " " : part;
      return part.charAt(0).toUpperCase() + part.slice(1).toLowerCase();
    })
    .join("");
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function buildStyle(accent: string, displayLabel: string): SegmentStyle {
  return {
    accent,
    bandFill: hexToRgba(accent, 0.14),
    bandBorder: hexToRgba(accent, 0.45),
    pillActiveBg: hexToRgba(accent, 0.2),
    pillActiveBorder: hexToRgba(accent, 0.65),
    pillText: accent,
    displayLabel,
  };
}

export function getSegmentStyle(label: string): SegmentStyle {
  const norm = label.trim().toLowerCase();
  const display = formatSegmentLabel(label);

  if (norm.includes("pre-chorus") || norm.includes("prechorus") || norm === "pre") {
    return buildStyle("#a78bfa", display);
  }
  if (norm.includes("chorus") || norm.includes("hook") || norm.includes("sabi") || norm.includes("drop")) {
    return buildStyle("#fbbf24", display);
  }
  if (norm.includes("intro")) {
    return buildStyle("#38bdf8", display);
  }
  if (norm.includes("verse")) {
    return buildStyle("#34d399", display);
  }
  if (norm.includes("bridge")) {
    return buildStyle("#fb7185", display);
  }
  if (
    norm.includes("inst") ||
    norm.includes("solo") ||
    norm.includes("dance") ||
    norm.includes("interlude") ||
    norm.includes("break")
  ) {
    return buildStyle("#818cf8", display);
  }
  if (norm.includes("outro") || norm.includes("ending")) {
    return buildStyle("#2dd4bf", display);
  }
  return buildStyle("#94a3b8", display);
}

export function getCurrentSegment(
  audio: AudioGrid,
  t: number,
): MusicSegment | null {
  const segments = audio.segments;
  if (!segments || segments.length === 0) return null;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const isLast = i === segments.length - 1;
    if (t >= seg.start && (t < seg.end || (isLast && t <= seg.end + 0.05))) {
      return seg;
    }
  }
  return null;
}

function estimateBeatDuration(audio: AudioGrid): number {
  const beats = audio.beats;
  if (beats && beats.length >= 2) {
    const diffs: number[] = [];
    for (let i = 1; i < Math.min(beats.length, 32); i++) {
      const d = beats[i] - beats[i - 1];
      if (d > 0.15 && d < 2.0) diffs.push(d);
    }
    if (diffs.length > 0) {
      diffs.sort((a, b) => a - b);
      return diffs[Math.floor(diffs.length / 2)];
    }
  }
  return 60 / (audio.bpm > 0 ? audio.bpm : 120);
}

export function getEightCountBars(
  audio: AudioGrid,
  duration: number,
): EightCountBar[] {
  const safeDuration = Math.max(0.1, duration);

  if (audio.bars_8count && audio.bars_8count.length > 0) {
    const zeroBased = audio.bars_8count[0].index === 0;
    return audio.bars_8count.map((b, i) => ({
      index: zeroBased ? i + 1 : b.index,
      start: Math.max(0, b.start_sec),
      end: Math.min(safeDuration, Math.max(b.start_sec + 0.05, b.end_sec)),
    }));
  }

  const downbeats = audio.downbeats;
  const beats = audio.beats;

  if (downbeats && downbeats.length > 0) {
    let beatsPerDownbeat = 4;
    if (downbeats.length >= 2 && beats && beats.length > 0) {
      const firstSpanCount = beats.filter(
        (b) => b >= downbeats[0] - 0.03 && b < downbeats[1] - 0.03,
      ).length;
      if (firstSpanCount >= 6) {
        beatsPerDownbeat = 8;
      }
    }

    const step = beatsPerDownbeat === 8 ? 1 : 2;
    const bars: EightCountBar[] = [];
    for (let i = 0; i < downbeats.length; i += step) {
      const start = Math.max(0, downbeats[i]);
      const nextIdx = i + step;
      const fallbackSpan = estimateBeatDuration(audio) * 8;
      const rawEnd =
        nextIdx < downbeats.length
          ? downbeats[nextIdx]
          : i + 1 < downbeats.length
            ? downbeats[i] + (downbeats[i + 1] - downbeats[i]) * 2
            : start + fallbackSpan;
      const end = Math.min(safeDuration, Math.max(start + 0.05, rawEnd));
      bars.push({
        index: bars.length + 1,
        start,
        end,
      });
    }
    return bars;
  }

  if (beats && beats.length > 0) {
    const offset = audio.downbeat_offset_sec || 0;
    let firstIdx = beats.findIndex((b) => b >= offset - 0.03);
    if (firstIdx < 0) firstIdx = 0;
    const beatDur = estimateBeatDuration(audio);
    const bars: EightCountBar[] = [];
    for (let i = firstIdx; i < beats.length; i += 8) {
      const start = Math.max(0, beats[i]);
      const end =
        i + 8 < beats.length
          ? beats[i + 8]
          : Math.min(safeDuration, start + beatDur * 8);
      bars.push({
        index: bars.length + 1,
        start,
        end: Math.max(start + 0.05, end),
      });
    }
    return bars;
  }

  const beatDur = 60 / (audio.bpm > 0 ? audio.bpm : 120);
  const barDur = beatDur * 8;
  const offset = Math.max(0, audio.downbeat_offset_sec || 0);
  const bars: EightCountBar[] = [];
  let cursor = offset;
  while (cursor < safeDuration - 0.01) {
    const end = Math.min(safeDuration, cursor + barDur);
    bars.push({
      index: bars.length + 1,
      start: cursor,
      end: Math.max(cursor + 0.05, end),
    });
    cursor += barDur;
  }
  if (bars.length === 0) {
    bars.push({ index: 1, start: 0, end: safeDuration });
  }
  return bars;
}

function findBarIndexAtTime(bars: EightCountBar[], t: number): number {
  if (bars.length === 0) return 0;
  if (t < bars[0].start) return 0;
  for (let i = 0; i < bars.length; i++) {
    if (t < bars[i].end) return i;
  }
  return bars.length - 1;
}

export function getCountInBar(
  audio: AudioGrid,
  bar: EightCountBar,
  t: number,
): number {
  const beats = audio.beats;
  if (beats && beats.length > 0) {
    let beatsInBar = 0;
    let passedInBar = 0;
    for (const b of beats) {
      if (b >= bar.start - 0.03 && b < bar.end - 0.03) {
        beatsInBar++;
        if (b <= t + 0.015) {
          passedInBar++;
        }
      }
    }
    if (beatsInBar > 0) {
      if (passedInBar <= 0) return 1;
      return ((passedInBar - 1) % 8) + 1;
    }
  }

  const span = Math.max(0.05, bar.end - bar.start);
  const frac = Math.max(0, Math.min(0.9999, (t - bar.start) / span));
  return Math.floor(frac * 8) + 1;
}

export function getMusicGridState(
  audio: AudioGrid,
  t: number,
  duration: number,
): MusicGridState {
  const bars = getEightCountBars(audio, duration);
  const barIdx = findBarIndexAtTime(bars, t);
  const bar = bars[barIdx] ?? { index: 1, start: 0, end: Math.max(0.1, duration) };
  const countIn8 = getCountInBar(audio, bar, t);

  return {
    barNumber: bar.index,
    countIn8,
    isDownbeat: countIn8 === 1,
    currentSegment: getCurrentSegment(audio, t),
    bpm: Math.round(audio.bpm > 0 ? audio.bpm : 0),
  };
}

const EDGE_SEC = 0.05;

function barsWithin(bars: EightCountBar[], range: LoopRange | undefined): EightCountBar[] {
  if (!range) return bars;
  const whole = bars.filter((b) => b.start >= range.start - EDGE_SEC && b.end <= range.end + EDGE_SEC);
  return whole.length > 0 ? whole : bars;
}

export function getEightCountRange(
  audio: AudioGrid,
  t: number,
  duration: number,
  range?: LoopRange,
): LoopRange {
  const bars = barsWithin(getEightCountBars(audio, duration), range);
  const barIdx = findBarIndexAtTime(bars, t);
  const bar = bars[barIdx];
  if (!bar) {
    return { start: 0, end: Math.max(0.1, duration) };
  }
  return {
    start: bar.start,
    end: Math.min(Math.max(0.1, duration), Math.max(bar.start + 0.1, bar.end)),
  };
}

export function shiftEightCountRange(
  audio: AudioGrid,
  currentRange: LoopRange,
  deltaBars: number,
  duration: number,
  range?: LoopRange,
): LoopRange {
  const bars = barsWithin(getEightCountBars(audio, duration), range);
  if (bars.length === 0) return currentRange;

  const midT = (currentRange.start + currentRange.end) * 0.5;
  let closestIdx = 0;
  let closestDist = Infinity;
  for (let i = 0; i < bars.length; i++) {
    const dist = Math.abs(bars[i].start - currentRange.start);
    if (dist < closestDist) {
      closestDist = dist;
      closestIdx = i;
    }
  }
  if (closestDist > 0.5) {
    closestIdx = findBarIndexAtTime(bars, midT);
  }

  const nextIdx = Math.max(0, Math.min(bars.length - 1, closestIdx + deltaBars));
  const bar = bars[nextIdx];
  return {
    start: bar.start,
    end: Math.min(Math.max(0.1, duration), Math.max(bar.start + 0.1, bar.end)),
  };
}

export function getBarTickTimes(audio: AudioGrid, duration: number): number[] {
  const bars = getEightCountBars(audio, duration);
  return bars.map((b) => b.start);
}
