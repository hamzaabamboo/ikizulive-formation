import type { AudioGrid } from "@shared/schema/formation.ts";
import { getEightCountBars } from "./musicGrid";

export interface Click {
  time: number;
  accent: boolean;
}

export interface MediaPosition {
  time: number;
  rate: number;
  running: boolean;
  limit: number;
}

const TICK_MS = 25;
const LOOKAHEAD_SEC = 0.12;
const HIDDEN_LOOKAHEAD_SEC = 1.3;
const LATE_SEC = 0.05;
const JUMP_SEC = 0.06;
const MATCH_SEC = 0.03;

export function buildClicks(audio: AudioGrid, duration: number): Click[] {
  const beats = audio.beats ?? [];
  if (beats.length === 0) return [];
  const starts = getEightCountBars(audio, duration).map((b) => b.start);
  let s = 0;
  return beats.map((time) => {
    while (s < starts.length && starts[s] < time - MATCH_SEC) s++;
    return { time, accent: s < starts.length && Math.abs(starts[s] - time) <= MATCH_SEC };
  });
}

export function firstClickFrom(clicks: Click[], time: number): number {
  let lo = 0;
  let hi = clicks.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (clicks[mid].time < time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function createContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  try {
    return new Ctor({ latencyHint: "interactive" });
  } catch {
    return null;
  }
}

function heardTime(ctx: AudioContext): number {
  const stamp = ctx.getOutputTimestamp?.();
  if (stamp?.contextTime && stamp.performanceTime) {
    return stamp.contextTime + (performance.now() - stamp.performanceTime) / 1000;
  }
  return ctx.currentTime - (ctx.outputLatency || ctx.baseLatency || 0);
}

export class MetronomeEngine {
  private ctx: AudioContext | null = null;
  private timer: ReturnType<typeof setInterval> | undefined;
  private pending = new Set<OscillatorNode>();
  private next = 0;
  private anchor: { heard: number; time: number; rate: number } | null = null;

  constructor(private readonly open: () => AudioContext | null = createContext) {}

  public prime(): AudioContext | null {
    this.ctx ??= this.open();
    if (this.ctx?.state === "suspended") void this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  public start(clicks: Click[], volume: () => number, position: () => MediaPosition): void {
    this.stop();
    const run = () => this.tick(clicks, volume(), position());
    run();
    this.timer = setInterval(run, TICK_MS);
  }

  public stop(): void {
    clearInterval(this.timer);
    this.timer = undefined;
    this.silence();
  }

  public tick(clicks: Click[], volume: number, media: MediaPosition): void {
    const ctx = this.prime();
    if (!ctx || ctx.state !== "running" || !media.running) {
      this.silence();
      return;
    }
    const heard = heardTime(ctx);
    const expected = this.anchor && this.anchor.time + (heard - this.anchor.heard) * this.anchor.rate;
    if (expected === null || this.anchor?.rate !== media.rate || Math.abs(expected - media.time) > JUMP_SEC) {
      this.silence();
      this.next = firstClickFrom(clicks, media.time - LATE_SEC);
    }
    this.anchor = { heard, time: media.time, rate: media.rate };

    const ahead = typeof document !== "undefined" && document.hidden ? HIDDEN_LOOKAHEAD_SEC : LOOKAHEAD_SEC;
    const horizon = Math.min(media.time + (ahead + ctx.currentTime - heard) * media.rate, media.limit - LATE_SEC);
    for (; this.next < clicks.length && clicks[this.next].time < horizon; this.next++) {
      const click = clicks[this.next];
      const when = heard + (click.time - media.time) / media.rate;
      if (when > ctx.currentTime - LATE_SEC) this.sound(ctx, when, click.accent, volume);
    }
  }

  public dispose(): void {
    this.stop();
    void this.ctx?.close().catch(() => {});
    this.ctx = null;
  }

  private silence(): void {
    for (const osc of this.pending) osc.stop(0);
    this.pending.clear();
    this.anchor = null;
  }

  private sound(ctx: AudioContext, when: number, accent: boolean, volume: number): void {
    const at = Math.max(ctx.currentTime, when);
    const length = accent ? 0.025 : 0.02;
    const peak = Math.max(0.01, Math.min(0.42, volume * (accent ? 0.42 : 0.24)));
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(accent ? 1100 : 760, at);
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.linearRampToValueAtTime(peak, at + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + length);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.onended = () => this.pending.delete(osc);
    osc.start(at);
    osc.stop(at + length + 0.004);
    this.pending.add(osc);
  }
}
