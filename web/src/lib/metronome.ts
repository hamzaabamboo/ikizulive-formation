import type { AudioGrid } from "@shared/schema/formation.ts";
import { getMusicGridState } from "./musicGrid";

export class MetronomeEngine {
  private ctx: AudioContext | null = null;
  private lastBeatTime = -Infinity;

  private ensureContext(): AudioContext | null {
    if (typeof window === "undefined") return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AudioCtx) return null;
      try {
        this.ctx = new AudioCtx();
      } catch {
        return null;
      }
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public prime(): void {
    this.ensureContext();
  }

  public reset(): void {
    this.lastBeatTime = -Infinity;
  }

  public triggerClick(isDownbeat: boolean, volume: number): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const durationSec = isDownbeat ? 0.025 : 0.02;
    const freq = isDownbeat ? 1100 : 760;
    const peakGain = Math.max(
      0.01,
      Math.min(0.42, volume * (isDownbeat ? 0.42 : 0.24)),
    );

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(freq, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peakGain, now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durationSec + 0.004);
  }

  public checkAndTrigger(
    prevTime: number,
    nextTime: number,
    audio: AudioGrid,
    duration: number,
    enabled: boolean,
    muted: boolean,
    volume: number,
  ): void {
    if (!enabled || muted || volume <= 0.001) return;
    const delta = nextTime - prevTime;
    if (delta <= 0 || delta > 0.25) return;

    const beats = audio.beats;
    if (!beats || beats.length === 0) return;

    let lo = 0;
    let hi = beats.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (beats[mid] <= prevTime) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }

    for (let i = lo; i < beats.length; i++) {
      const beatT = beats[i];
      if (beatT > nextTime) break;
      if (beatT <= prevTime) continue;
      if (Math.abs(beatT - this.lastBeatTime) < 0.02) continue;

      this.lastBeatTime = beatT;
      const state = getMusicGridState(audio, beatT + 0.005, duration);
      this.triggerClick(state.isDownbeat, volume);
    }
  }

  public dispose(): void {
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
