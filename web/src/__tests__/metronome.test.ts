import { describe, expect, it } from "vitest";
import type { AudioGrid } from "@shared/schema/formation.ts";
import { MetronomeEngine, buildClicks, type MediaPosition } from "../lib/metronome";
import { clipToRange, needsRestart, resolvePlayRange } from "../lib/playRange";

const PERIOD = 0.5;
const audio: AudioGrid = {
  bpm: 120,
  downbeat_offset_sec: 0,
  beats: Array.from({ length: 40 }, (_, i) => i * PERIOD),
  bars_8count: [
    { index: 1, start_sec: 0, end_sec: 4 },
    { index: 2, start_sec: 4, end_sec: 7 },
    { index: 3, start_sec: 7, end_sec: 11 },
  ],
  formations: [],
};

class FakeContext {
  state = "running";
  currentTime = 0;
  outputLatency = 0;
  destination = {};
  started: { at: number; accent: boolean; cancelled: boolean }[] = [];
  createGain() {
    const param = { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} };
    return { gain: param, connect() {} };
  }
  createOscillator() {
    const entry = { at: 0, accent: false, cancelled: false };
    return {
      type: "",
      frequency: { setValueAtTime: (hz: number) => (entry.accent = hz > 1000) },
      connect() {},
      start: (at: number) => {
        entry.at = at;
        this.started.push(entry);
      },
      stop: (at: number) => {
        if (at === 0 && entry.at > this.currentTime) entry.cancelled = true;
      },
    };
  }
  resume = async () => {};
  close = async () => {};
}

function play(position: (wall: number) => MediaPosition, seconds: number, frame = 0.025, latency = 0.04) {
  const ctx = new FakeContext();
  ctx.outputLatency = latency;
  const engine = new MetronomeEngine(() => ctx as unknown as AudioContext);
  const clicks = buildClicks(audio, 20);
  for (let wall = 0; wall < seconds; wall += frame) {
    ctx.currentTime = wall;
    engine.tick(clicks, 0.5, position(wall));
  }
  return ctx.started.filter((c) => !c.cancelled).map((c) => ({ heardAt: c.at + ctx.outputLatency, accent: c.accent }));
}

describe("metronome", () => {
  it("accents the first beat of every 8-count, including after a short one", () => {
    const accents = buildClicks(audio, 20).filter((c) => c.accent).map((c) => c.time);
    expect(accents).toEqual([0, 4, 7]);
  });

  it("is heard on the beat at every speed despite output delay and uneven ticks", () => {
    for (const rate of [0.5, 0.75, 1]) {
      const heard = play((wall) => ({ time: 0.2 + wall * rate, rate, running: true, limit: 20 }), 8, 0.031);
      expect(heard.length).toBeGreaterThan(6);
      heard.forEach(({ heardAt }, i) => {
        expect(0.2 + heardAt * rate).toBeCloseTo((i + 1) * PERIOD, 3);
      });
    }
  });

  it("clicks once per beat across a loop and never past the loop end", () => {
    const heard = play((wall) => ({ time: 2 + (wall % 2), rate: 1, running: true, limit: 4 }), 6, 0.025, 0.02);
    const beats = heard.map(({ heardAt }) => Math.round(heardAt / PERIOD));
    expect(new Set(beats).size).toBe(beats.length);
    expect(beats.length).toBeGreaterThanOrEqual(11);
  });

  it("drops scheduled clicks when playback stalls or jumps", () => {
    const heard = play(
      (wall) => ({ time: wall < 0.35 ? wall : wall + 0.27, rate: 1, running: wall < 1 || wall > 1.4, limit: 20 }),
      2.2,
    );
    const media = heard.map(({ heardAt }) => (heardAt < 0.4 ? heardAt : heardAt + 0.27));
    media.forEach((t) => expect(Math.abs(t / PERIOD - Math.round(t / PERIOD))).toBeLessThanOrEqual(0.1));
  });
});

describe("play range", () => {
  it("opens and closes on the cut points and ignores unusable ones", () => {
    expect(resolvePlayRange([2, 90], 100)).toEqual({ start: 2, end: 90 });
    expect(resolvePlayRange(undefined, 100)).toEqual({ start: 0, end: 100 });
    expect(resolvePlayRange([50, 50], 100)).toEqual({ start: 0, end: 100 });
  });

  it("clips loops and restarts from the first cut point", () => {
    const range = { start: 2, end: 90 };
    expect(clipToRange(range, { start: 0, end: 10 })).toEqual({ start: 2, end: 10 });
    expect(clipToRange(range, { start: 80, end: 99 })).toEqual({ start: 80, end: 90 });
    expect(needsRestart(range, 0)).toBe(true);
    expect(needsRestart(range, 90)).toBe(true);
    expect(needsRestart(range, 40)).toBe(false);
  });
});
