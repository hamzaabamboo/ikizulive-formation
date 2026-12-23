import { describe, expect, it } from "vitest";
import { createFollower } from "../lib/followClock";
import type { VideoClock } from "../lib/videoClock";

const FRAME_MS = 1000 / 60;

function simulate(seekLagMs = 0) {
  let wall = 0;
  let playing = false;
  let time = 0;
  let rate = 1;
  let busyUntil = 0;
  const seeks: number[] = [];
  const clock = {
    kind: "file",
    now: () => time,
    duration: () => 300,
    play: () => void (playing = true),
    pause: () => void (playing = false),
    seek: (t: number) => {
      seeks.push(t);
      time = t;
      busyUntil = wall + seekLagMs;
    },
    stalled: () => wall < busyUntil,
    setRate: (next: number) => void (rate = next),
    setVolume: () => {},
    setMuted: () => {},
    destroy: () => {},
  } as VideoClock;
  const follow = createFollower(clock);
  const leader = { time: 0, playing: false, stalled: false, rate: 1 };
  const run = (ms: number) => {
    for (const end = wall + ms; wall < end; wall += FRAME_MS) {
      if (leader.playing && !leader.stalled) leader.time += (FRAME_MS / 1000) * leader.rate;
      if (playing && wall >= busyUntil) time += (FRAME_MS / 1000) * rate;
      follow(leader, wall);
    }
  };
  return { leader, run, seeks, drift: () => time - leader.time, isPlaying: () => playing, dropPlay: () => void (playing = false), rate: () => rate };
}

describe("createFollower", () => {
  it("joins a leader that is already playing and closes the gap without more seeks", () => {
    const sim = simulate(300);
    Object.assign(sim.leader, { time: 70, playing: true });
    sim.run(4000);
    expect(sim.seeks).toHaveLength(1);
    expect(Math.abs(sim.drift())).toBeLessThan(0.06);
    expect(sim.rate()).toBe(1);
  });

  it("follows a jump and lands closer once it knows how long a seek takes", () => {
    const sim = simulate(300);
    Object.assign(sim.leader, { time: 70, playing: true });
    sim.run(3000);
    sim.leader.time = 20;
    sim.run(500);
    expect(Math.abs(sim.drift())).toBeLessThan(0.06);
  });

  it("matches the picked speed and a paused position", () => {
    const sim = simulate();
    Object.assign(sim.leader, { time: 10, playing: true, rate: 0.5 });
    sim.run(2000);
    expect(sim.rate()).toBe(0.5);
    sim.leader.playing = false;
    sim.leader.time = 42;
    sim.run(1000);
    expect(sim.isPlaying()).toBe(false);
    expect(sim.drift()).toBe(0);
  });

  it("asks again when its own player dropped the play request", () => {
    const sim = simulate();
    Object.assign(sim.leader, { time: 10, playing: true });
    sim.run(1000);
    sim.dropPlay();
    sim.run(4500);
    expect(sim.isPlaying()).toBe(true);
    expect(Math.abs(sim.drift())).toBeLessThan(0.06);
  });

  it("waits when the leader is stuck", () => {
    const sim = simulate();
    Object.assign(sim.leader, { time: 70, playing: true, stalled: true });
    sim.run(1500);
    expect(sim.isPlaying()).toBe(false);
    sim.leader.stalled = false;
    sim.run(1500);
    expect(sim.isPlaying()).toBe(true);
    sim.leader.stalled = true;
    sim.run(1500);
    expect(sim.isPlaying()).toBe(false);
  });
});
