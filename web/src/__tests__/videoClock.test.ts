import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createYouTubeClock } from "../lib/videoClock";

type Events = { onReady: () => void; onStateChange: (e: { data: number }) => void; onError: (e: { data: number }) => void };

class FakePlayer {
  static last: FakePlayer;
  time = 0;
  loaded: { videoId: string; startSeconds: number }[] = [];
  cued: { videoId: string; startSeconds: number }[] = [];
  events: Events;
  constructor(_: unknown, options: { events: Events }) {
    FakePlayer.last = this;
    this.events = options.events;
    queueMicrotask(() => this.events.onReady());
  }
  playVideo = () => this.events.onStateChange({ data: 1 });
  pauseVideo = () => this.events.onStateChange({ data: 2 });
  seekTo = (t: number) => {
    this.time = t;
  };
  getCurrentTime = () => this.time;
  getDuration = () => 300;
  getVideoLoadedFraction = () => 1;
  setPlaybackRate = () => {};
  setVolume = () => {};
  mute = () => {};
  unMute = () => {};
  destroy = () => {};
  loadVideoById = (video: { videoId: string; startSeconds: number }) => {
    this.loaded.push(video);
    this.time = 0;
    this.events.onStateChange({ data: -1 });
  };
  cueVideoById = (video: { videoId: string; startSeconds: number }) => {
    this.cued.push(video);
    this.time = 0;
    this.events.onStateChange({ data: 5 });
  };
}

async function open() {
  const onError = vi.fn();
  const onPlayingChange = vi.fn();
  const clock = await createYouTubeClock({
    container: { replaceChildren() {} } as unknown as HTMLElement,
    videoId: "song",
    width: 1,
    height: 1,
    handlers: { onPlayingChange, onEnded() {}, onDuration() {}, onError },
  });
  return { clock, onError, onPlayingChange, player: FakePlayer.last };
}

describe("YouTube drop-outs", () => {
  beforeEach(() => {
    vi.stubGlobal("window", { YT: { Player: FakePlayer }, location: { origin: "" } });
    vi.stubGlobal("document", { createElement: () => ({}) });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("reloads at the same second and keeps showing that time while it loads", async () => {
    const { clock, onError, player } = await open();
    clock.play();
    player.time = 50.8;
    clock.now();
    player.events.onError({ data: 5 });
    expect(player.loaded).toEqual([{ videoId: "song", startSeconds: 50.8 }]);
    expect(onError).not.toHaveBeenCalled();
    expect(clock.now()).toBeCloseTo(50.8);
    expect(clock.stalled()).toBe(true);
    player.time = 50.8;
    player.events.onStateChange({ data: 1 });
    expect(clock.stalled()).toBe(false);
    expect(clock.now()).toBeCloseTo(50.8, 1);
  });

  it("says so within seconds when the reload does not start playing", async () => {
    vi.useFakeTimers();
    const { clock, onError, player } = await open();
    clock.play();
    player.time = 59.9;
    clock.now();
    player.events.onError({ data: 5 });
    vi.advanceTimersByTime(5000);
    expect(onError).not.toHaveBeenCalled();
    vi.advanceTimersByTime(2000);
    expect(onError).toHaveBeenCalledTimes(1);
    vi.useRealTimers();
  });

  it("stays paused when it was paused, and gives up on the second failure", async () => {
    const { clock, onError, player } = await open();
    clock.play();
    player.time = 12;
    clock.now();
    clock.pause();
    player.events.onError({ data: 5 });
    expect(player.loaded).toHaveLength(0);
    expect(player.cued).toHaveLength(1);
    expect(player.cued[0].startSeconds).toBeCloseTo(12);
    expect(onError).not.toHaveBeenCalled();
    player.events.onError({ data: 5 });
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it("notices a video that plays although YouTube never said so", async () => {
    const { clock, onPlayingChange, player } = await open();
    player.playVideo = () => player.events.onStateChange({ data: -1 });
    clock.play();
    expect(onPlayingChange).toHaveBeenLastCalledWith(false);
    for (const t of [0.25, 0.5, 0.75]) {
      player.time = t;
      clock.now();
    }
    expect(onPlayingChange).toHaveBeenLastCalledWith(true);
    expect(clock.stalled()).toBe(false);
  });

  it("does not take a jump or a paused video for playing", async () => {
    const { clock, onPlayingChange, player } = await open();
    player.playVideo = () => player.events.onStateChange({ data: -1 });
    clock.play();
    for (const t of [20, 60, 5, 90]) {
      player.time = t;
      clock.now();
    }
    clock.pause();
    for (const t of [90.2, 90.4, 90.6, 90.8]) {
      player.time = t;
      clock.now();
    }
    expect(onPlayingChange).not.toHaveBeenCalledWith(true);
  });

  it("reports videos that cannot be embedded at once", async () => {
    const { clock, onError, player } = await open();
    clock.play();
    player.events.onError({ data: 150 });
    expect(onError).toHaveBeenCalledTimes(1);
  });
});
