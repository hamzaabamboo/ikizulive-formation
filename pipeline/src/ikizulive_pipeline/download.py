from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

from .paths import VideoPaths

VIDEO_FORMAT = "bv*[height=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height=1080]+ba/b[height<=1080]"
ENV = {**os.environ, "DO_NOT_TRACK": "1"}


def download_video(paths: VideoPaths) -> dict:
    paths.dir.mkdir(parents=True, exist_ok=True)
    if not paths.video.exists():
        subprocess.run(
            [
                "yt-dlp", "--no-playlist", "--no-progress", "-f", VIDEO_FORMAT,
                "--merge-output-format", "mp4", "-o", str(paths.video),
                f"https://www.youtube.com/watch?v={paths.video_id}",
            ],
            check=True,
            env=ENV,
        )
    if not paths.audio.exists():
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(paths.video), "-vn",
                "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(paths.audio),
            ],
            check=True,
        )
    meta = {**probe_video(paths.video), "title": fetch_title(paths.video_id)}
    paths.meta.write_text(json.dumps(meta, indent=1))
    return meta


def fetch_title(video_id: str) -> str:
    query = urllib.parse.urlencode({"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"})
    with urllib.request.urlopen(f"https://www.youtube.com/oembed?{query}", timeout=30) as response:
        return json.load(response)["title"]


def probe_video(video: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration",
            "-of", "json", str(video),
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    return {
        "codec": stream["codec_name"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(num) / int(den),
        "frame_count": int(stream["nb_read_frames"]),
        "duration_sec": float(stream["duration"]),
    }
