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
  duration: () => number;
  play: () => void;
  pause: () => void;
  seek: (t: number) => void;
  setRate: (rate: number) => void;
  setVolume: (volume: number) => void;
  setMuted: (muted: boolean) => void;
  destroy: () => void;
}

const YT_ERROR_MESSAGES: Record<number, string> = {
  2: "YouTube rejected the video id.",
  5: "YouTube stopped playback inside this embedded player. Open the video on YouTube, or load a local .mp4 from the Files menu.",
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
  setPlaybackRate: (rate: number) => void;
  setVolume: (volume: number) => void;
  mute: () => void;
  unMute: () => void;
  destroy: () => void;
  unloadModule?: (module: string) => void;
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

const YT_STATE_ENDED = 0;
const YT_STATE_PLAYING = 1;
const YT_STATE_BUFFERING = 3;
const YT_FRESH_SNAP_SEC = 0.1;
const YT_FRESH_GAIN = 0.5;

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
  let estimate = startSeconds;
  let lastWall = performance.now();
  let lastRaw = Number.NaN;
  let advancing = false;
  let rate = 1;
  let wantPaused = true;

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
        onStateChange: ({ data }) => {
          if (wantPaused && (data === YT_STATE_PLAYING || data === YT_STATE_BUFFERING)) {
            if (data === YT_STATE_PLAYING) player?.pauseVideo();
            return;
          }
          const wasAdvancing = advancing;
          advancing = data === YT_STATE_PLAYING;
          if (advancing && !wasAdvancing) lastWall = performance.now();
          if (data === YT_STATE_ENDED) handlers.onEnded();
          handlers.onPlayingChange(data === YT_STATE_PLAYING || data === YT_STATE_BUFFERING);
        },
        onError: ({ data }) => {
          const message = YT_ERROR_MESSAGES[data] ?? `${PLAYER_ERROR_PREFIX} ${data}.`;
          handlers.onError(message);
          reject(new Error(message));
        },
      },
    });
  });
  await ready;
  const p = player as unknown as YTPlayer;
  handlers.onDuration(p.getDuration());

  const now = () => {
    const wall = performance.now();
    if (advancing) estimate += ((wall - lastWall) / 1000) * rate;
    lastWall = wall;
    const raw = p.getCurrentTime();
    if (raw !== lastRaw) {
      lastRaw = raw;
      const err = raw - estimate;
      estimate =
        !advancing || Math.abs(err) > YT_FRESH_SNAP_SEC ? raw : estimate + err * YT_FRESH_GAIN;
    }
    return estimate;
  };

  return {
    kind: "youtube",
    now,
    duration: () => p.getDuration(),
    play: () => {
      wantPaused = false;
      p.playVideo();
    },
    pause: () => {
      wantPaused = true;
      advancing = false;
      p.pauseVideo();
    },
    seek: (t) => {
      p.seekTo(t, true);
      estimate = t;
      lastRaw = p.getCurrentTime();
      lastWall = performance.now();
    },
    setRate: (next) => {
      rate = next;
      p.setPlaybackRate(next);
    },
    setVolume: (volume) => p.setVolume(Math.round(volume * 100)),
    setMuted: (muted) => (muted ? p.mute() : p.unMute()),
    destroy: () => {
      p.destroy();
    },
  };
}

export function createFileClock(
  video: HTMLVideoElement,
  handlers: VideoClockHandlers,
): VideoClock {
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
    duration: () => (Number.isFinite(video.duration) ? video.duration : 0),
    play: () => void video.play(),
    pause: () => video.pause(),
    seek: (t) => {
      video.currentTime = t;
    },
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
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("ended", onEnded);
      video.removeEventListener("loadedmetadata", onMeta);
    },
  };
}
