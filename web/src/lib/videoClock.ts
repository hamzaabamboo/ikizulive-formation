export interface VideoClockHandlers {
  onPlayingChange: (playing: boolean) => void;
  onEnded: () => void;
  onDuration: (durationSec: number) => void;
  onError: (message: string) => void;
}

export interface VideoClock {
  kind: "youtube" | "file";
  videoElement?: HTMLVideoElement;
  now: () => number;
  frameTime?: () => number;
  duration: () => number;
  play: () => void;
  pause: () => void;
  seek: (t: number) => void;
  stalled: () => boolean;
  setRate: (rate: number) => void;
  setVolume: (volume: number) => void;
  setMuted: (muted: boolean) => void;
  destroy: () => void;
}

const YT_ERROR_MESSAGES: Record<number, string> = {
  2: "YouTube rejected the video id.",
  5: "YouTube cut this video off in this browser. Try another browser, or load a local .mp4 from the Files menu.",
  100: "This video was removed or made private on YouTube.",
  101: "The owner does not allow this video to play outside YouTube.",
  150: "The owner does not allow this video to play outside YouTube.",
};

const PLAYER_ERROR_PREFIX = "YouTube player error";

export function isPlayerErrorMessage(message: string | null): boolean {
  if (!message) return false;
  return message.startsWith(PLAYER_ERROR_PREFIX) || Object.values(YT_ERROR_MESSAGES).includes(message);
}

interface YTPlayer {
  playVideo: () => void;
  pauseVideo: () => void;
  seekTo: (seconds: number, allowSeekAhead: boolean) => void;
  getCurrentTime: () => number;
  getDuration: () => number;
  getVideoLoadedFraction: () => number;
  setPlaybackRate: (rate: number) => void;
  setVolume: (volume: number) => void;
  mute: () => void;
  unMute: () => void;
  destroy: () => void;
  unloadModule?: (module: string) => void;
  loadVideoById: (video: { videoId: string; startSeconds: number }) => void;
  cueVideoById: (video: { videoId: string; startSeconds: number }) => void;
}

interface YTPlayerOptions {
  videoId: string;
  width: number | string;
  height: number | string;
  playerVars: Record<string, string | number>;
  events: {
    onReady: () => void;
    onStateChange: (e: { data: number }) => void;
    onError: (e: { data: number }) => void;
  };
}

interface YTNamespace {
  Player: new (host: HTMLElement, options: YTPlayerOptions) => YTPlayer;
}

declare global {
  interface Window {
    YT?: YTNamespace;
    onYouTubeIframeAPIReady?: () => void;
  }
}

const YT_STATE_UNSTARTED = -1;
const YT_STATE_CUED = 5;
const YT_STATE_ENDED = 0;
const YT_STATE_PLAYING = 1;
const YT_STATE_BUFFERING = 3;
const YT_MAX_EXTRAPOLATE_SEC = 0.3;
const YT_SEEK_SETTLED_SEC = 0.5;
const YT_SEEK_TIMEOUT_MS = 1000;
const YT_LOADED_SLACK_SEC = 0.05;
const YT_DROPPED_OUT = 5;
const YT_REVIVE_AGAIN_MS = 90000;
const YT_REVIVE_PATIENCE_MS = 6000;
const YT_BLOCKED_MS = 5000;

let apiPromise: Promise<YTNamespace> | null = null;

function loadYouTubeApi(): Promise<YTNamespace> {
  if (window.YT?.Player) return Promise.resolve(window.YT);
  if (!apiPromise) {
    apiPromise = new Promise((resolve, reject) => {
      const previous = window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady = () => {
        previous?.();
        if (window.YT) resolve(window.YT);
      };
      const script = document.createElement("script");
      script.src = "https://www.youtube.com/iframe_api";
      script.onerror = () => {
        apiPromise = null;
        reject(new Error("Could not load the YouTube player"));
      };
      document.head.appendChild(script);
    });
  }
  return apiPromise;
}

export interface YouTubeClockOptions {
  container: HTMLElement;
  videoId: string;
  width: number | string;
  height: number | string;
  startSeconds?: number;
  handlers: VideoClockHandlers;
}

export async function createYouTubeClock({
  container,
  videoId,
  width,
  height,
  startSeconds = 0,
  handlers,
}: YouTubeClockOptions): Promise<VideoClock> {
  const YT = await loadYouTubeApi();
  const host = document.createElement("div");
  container.replaceChildren(host);

  let player: YTPlayer | null = null;
  let rawValue = startSeconds;
  let rawWall = performance.now();
  let ytState = YT_STATE_UNSTARTED;
  let shown = false;
  let revivedAt = -Infinity;
  let giveUp: ReturnType<typeof setTimeout> | undefined;
  let advancing = false;
  let rate = 1;
  let wantPaused = true;
  let seekTarget: number | null = null;
  let seekWall = 0;
  let seekFrom = startSeconds;
  let superseded: number[] = [];
  let drift = 0;
  let driftWall = performance.now();
  let advertTime = Number.NaN;
  let advertWall = Infinity;

  const accrueDrift = () => {
    const wall = performance.now();
    if (advancing) drift += ((wall - driftWall) / 1000) * rate;
    driftWall = wall;
  };

  const stopWaiting = () => {
    clearTimeout(giveUp);
    giveUp = undefined;
  };

  const waitForFootage = () => {
    stopWaiting();
    giveUp = setTimeout(() => fail(YT_DROPPED_OUT), YT_REVIVE_PATIENCE_MS);
  };

  const revive = (): boolean => {
    if (!player || !shown) return false;
    const wall = performance.now();
    if (wall - revivedAt < YT_REVIVE_AGAIN_MS) return false;
    revivedAt = wall;
    advancing = false;
    seekTarget = seekTarget ?? rawValue;
    seekWall = wall;
    seekFrom = 0;
    drift = 0;
    superseded = [];
    const video = { videoId, startSeconds: seekTarget };
    if (wantPaused) player.cueVideoById(video);
    else {
      player.loadVideoById(video);
      waitForFootage();
    }
    player.setPlaybackRate(rate);
    return true;
  };

  const fail = (code: number): string => {
    stopWaiting();
    advancing = false;
    wantPaused = true;
    seekTarget = null;
    superseded = [];
    handlers.onPlayingChange(false);
    const message = YT_ERROR_MESSAGES[code] ?? `${PLAYER_ERROR_PREFIX} ${code}.`;
    handlers.onError(message);
    return message;
  };

  const onState = (state: number) => {
    ytState = state;
    advertWall = performance.now();
    if (wantPaused && (state === YT_STATE_PLAYING || state === YT_STATE_BUFFERING)) {
      if (state === YT_STATE_PLAYING) player?.pauseVideo();
      return;
    }
    accrueDrift();
    advancing = state === YT_STATE_PLAYING;
    shown ||= advancing;
    if (advancing) stopWaiting();
    rawWall = performance.now();
    if (state === YT_STATE_ENDED) handlers.onEnded();
    if (state === YT_STATE_UNSTARTED && !wantPaused) return;
    handlers.onPlayingChange(state === YT_STATE_PLAYING || state === YT_STATE_BUFFERING);
  };

  const awaitingFootage = (raw: number): boolean => {
    if (ytState !== YT_STATE_UNSTARTED) return false;
    const wall = performance.now();
    if (raw !== advertTime) {
      advertTime = raw;
      advertWall = wall;
      if (giveUp !== undefined) waitForFootage();
    } else if (!wantPaused && wall - advertWall > YT_BLOCKED_MS) {
      advertWall = Infinity;
      handlers.onPlayingChange(false);
    }
    return true;
  };

  const ready = new Promise<void>((resolve, reject) => {
    player = new YT.Player(host, {
      videoId,
      width,
      height,
      playerVars: {
        playsinline: 1,
        controls: 0,
        disablekb: 1,
        rel: 0,
        modestbranding: 1,
        iv_load_policy: 3,
        fs: 0,
        cc_load_policy: 0,
        start: Math.floor(startSeconds),
        origin: window.location.origin,
      },
      events: {
        onReady: () => {
          player?.unloadModule?.("captions");
          resolve();
        },
        onStateChange: ({ data }) => onState(data),
        onError: ({ data }) => {
          if (data === YT_DROPPED_OUT && revive()) return;
          reject(new Error(fail(data)));
        },
      },
    });
  });
  await ready;
  const p = player as unknown as YTPlayer;
  let destroyed = false;
  const send = (command: () => void) => {
    if (!destroyed) command();
  };
  handlers.onDuration(p.getDuration());

  const seekPending = (raw: number) => {
    if (seekTarget === null) return false;
    accrueDrift();
    const elapsed = performance.now() - seekWall;
    const offTarget = Math.abs(raw - seekTarget);
    const reached =
      offTarget <= YT_SEEK_SETTLED_SEC &&
      offTarget <= Math.abs(raw - (seekFrom + drift)) &&
      superseded.every((stale) => offTarget < Math.abs(raw - (stale + drift)));
    const loading = [YT_STATE_BUFFERING, YT_STATE_UNSTARTED, YT_STATE_CUED].includes(ytState);
    if (!reached && (elapsed <= YT_SEEK_TIMEOUT_MS || loading)) return true;
    seekTarget = null;
    superseded = [];
    rawWall = performance.now();
    return false;
  };

  const now = () => {
    const raw = p.getCurrentTime();
    if (awaitingFootage(raw)) return seekTarget ?? rawValue;
    const wall = performance.now();
    if (seekPending(raw)) return seekTarget as number;
    if (raw !== rawValue) {
      rawValue = raw;
      rawWall = wall;
    }
    if (!advancing) return rawValue;
    return rawValue + Math.min((wall - rawWall) / 1000, YT_MAX_EXTRAPOLATE_SEC) * rate;
  };

  const stalled = () => {
    if (!shown || ytState === YT_STATE_UNSTARTED) return true;
    if (ytState === YT_STATE_BUFFERING) return true;
    if (seekPending(p.getCurrentTime())) return true;
    const total = p.getDuration();
    return total > 0 && p.getCurrentTime() > p.getVideoLoadedFraction() * total + YT_LOADED_SLACK_SEC;
  };

  return {
    kind: "youtube",
    now,
    duration: () => p.getDuration(),
    play: () => {
      wantPaused = false;
      send(() => p.playVideo());
    },
    pause: () => {
      wantPaused = true;
      accrueDrift();
      advancing = false;
      send(() => p.pauseVideo());
    },
    seek: (t) => {
      superseded = seekPending(p.getCurrentTime()) ? [...superseded, seekTarget as number] : [];
      seekFrom = p.getCurrentTime();
      drift = 0;
      driftWall = performance.now();
      seekTarget = t;
      rawValue = t;
      rawWall = performance.now();
      seekWall = rawWall;
      send(() => p.seekTo(t, true));
    },
    stalled,
    setRate: (next) => {
      accrueDrift();
      rate = next;
      send(() => p.setPlaybackRate(next));
    },
    setVolume: (volume) => send(() => p.setVolume(Math.round(volume * 100))),
    setMuted: (muted) => send(() => (muted ? p.mute() : p.unMute())),
    destroy: () => {
      stopWaiting();
      send(() => p.destroy());
      destroyed = true;
    },
  };
}

export function createFileClock(
  video: HTMLVideoElement,
  handlers: VideoClockHandlers,
): VideoClock {
  let presented: number | null = null;
  let callbackId: number | undefined;
  const onFrame: VideoFrameRequestCallback = (_, metadata) => {
    presented = metadata.mediaTime;
    callbackId = video.requestVideoFrameCallback(onFrame);
  };
  if (typeof video.requestVideoFrameCallback === "function") {
    callbackId = video.requestVideoFrameCallback(onFrame);
  }
  const onPlay = () => handlers.onPlayingChange(true);
  const onPause = () => handlers.onPlayingChange(false);
  const onEnded = () => handlers.onEnded();
  const onMeta = () => {
    if (Number.isFinite(video.duration)) handlers.onDuration(video.duration);
  };
  video.addEventListener("play", onPlay);
  video.addEventListener("pause", onPause);
  video.addEventListener("ended", onEnded);
  video.addEventListener("loadedmetadata", onMeta);
  if (video.readyState >= 1) onMeta();
  video.preservesPitch = true;

  return {
    kind: "file",
    videoElement: video,
    now: () => video.currentTime,
    frameTime: () => presented ?? video.currentTime,
    duration: () => (Number.isFinite(video.duration) ? video.duration : 0),
    play: () => void video.play(),
    pause: () => video.pause(),
    seek: (t) => {
      video.currentTime = t;
    },
    stalled: () => video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA,
    setRate: (rate) => {
      video.playbackRate = rate;
    },
    setVolume: (volume) => {
      video.volume = volume;
    },
    setMuted: (muted) => {
      video.muted = muted;
    },
    destroy: () => {
      if (callbackId !== undefined) video.cancelVideoFrameCallback(callbackId);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("ended", onEnded);
      video.removeEventListener("loadedmetadata", onMeta);
    },
  };
}
