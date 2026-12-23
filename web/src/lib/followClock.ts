import type { VideoClock } from "./videoClock";

const RESEEK_SEC = 0.75;
const NUDGE_ON_SEC = 0.06;
const NUDGE_OFF_SEC = 0.02;
const NUDGE_RATE = 0.25;
const PAUSED_SLACK_SEC = 0.04;
const SEEK_EVERY_MS = 400;
const MAX_LEAD_SEC = 1;
const STALL_GRACE_MS = 1000;
const RETRY_PLAY_MS = 2000;
const PROGRESS_SEC = 0.3;

export interface Leader {
  time: number;
  playing: boolean;
  stalled: boolean;
  rate: number;
}

export function createFollower(clock: VideoClock): (leader: Leader, wall: number) => void {
  let playing = false;
  let rate = Number.NaN;
  let soughtAt = -Infinity;
  let leaderMovedAt = -Infinity;
  let anchor = 0;
  let progressedAt = -Infinity;
  let lead = 0;
  let measureLead = false;

  const setRate = (next: number) => {
    if (next === rate) return;
    rate = next;
    clock.setRate(next);
  };

  const seek = (time: number, wall: number) => {
    soughtAt = wall;
    anchor = time;
    clock.seek(time);
  };

  return (leader, wall) => {
    if (!leader.stalled) leaderMovedAt = wall;
    const shouldPlay = leader.playing && wall - leaderMovedAt < STALL_GRACE_MS;
    if (shouldPlay !== playing) {
      playing = shouldPlay;
      progressedAt = wall;
      anchor = clock.now();
      if (playing) clock.play();
      else clock.pause();
    }
    if (clock.now() - anchor > PROGRESS_SEC) {
      anchor = clock.now();
      progressedAt = wall;
    }
    if (playing && wall - progressedAt > RETRY_PLAY_MS) {
      progressedAt = wall;
      clock.play();
    }
    if (Number.isNaN(rate)) setRate(leader.rate);
    if (leader.stalled || wall - soughtAt < SEEK_EVERY_MS) return;

    const drift = clock.now() - leader.time;
    if (!playing) {
      if (Math.abs(drift) <= PAUSED_SLACK_SEC) return;
      seek(leader.time, wall);
      return;
    }
    if (clock.stalled()) return;
    if (measureLead) {
      measureLead = false;
      lead = Math.min(MAX_LEAD_SEC, Math.max(0, lead - drift));
    }
    if (Math.abs(drift) > RESEEK_SEC) {
      measureLead = true;
      setRate(leader.rate);
      seek(leader.time + lead * leader.rate, wall);
      return;
    }
    const nudging = rate !== leader.rate;
    if (Math.abs(drift) > (nudging ? NUDGE_OFF_SEC : NUDGE_ON_SEC)) {
      setRate(leader.rate - Math.sign(drift) * NUDGE_RATE);
    } else {
      setRate(leader.rate);
    }
  };
}
