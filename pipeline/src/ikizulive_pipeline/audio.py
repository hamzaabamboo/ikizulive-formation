from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

from shared.schema.formation import AudioGrid, BarMarker, MusicSegment


def compute_rms_30hz(wav_path: Path, duration_sec: float | None = None) -> list[float]:
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    dur = float(duration_sec) if duration_sec is not None else (len(y) / float(sr))
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    if len(rms) == 0:
        return []
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    n_30hz = max(1, int(round(dur * 30.0)))
    target_t = np.arange(n_30hz, dtype=np.float64) / 30.0
    interp_rms = np.interp(target_t, rms_times, rms.astype(np.float64))
    max_val = float(np.max(interp_rms))
    if max_val > 1e-9:
        norm = np.clip(interp_rms / max_val, 0.0, 1.0)
    else:
        norm = np.zeros_like(interp_rms)
    return [round(float(v), 3) for v in norm]


def _segment_label_at(t: float, segments: list[MusicSegment]) -> str | None:
    for seg in segments:
        if seg.start <= t < seg.end:
            return seg.label
    return segments[-1].label if segments else None


def derive_bars_8count(
    beats: list[float],
    downbeats: list[float],
    segments: list[MusicSegment],
    duration_sec: float,
) -> list[BarMarker]:
    bars: list[BarMarker] = []
    anchors = downbeats[::2] if len(downbeats) >= 2 else beats[::8]
    for idx, start_t in enumerate(anchors):
        end_t = anchors[idx + 1] if idx + 1 < len(anchors) else duration_sec
        if end_t <= start_t:
            continue
        mid_t = 0.5 * (start_t + end_t)
        bars.append(
            BarMarker(
                index=idx + 1,
                start_sec=round(float(start_t), 3),
                end_sec=round(float(end_t), 3),
                label=_segment_label_at(mid_t, segments),
            )
        )
    return bars


def build_audio_grid(
    wav_path: Path | None,
    music_analysis_path: Path | None,
    duration_sec: float,
) -> AudioGrid:
    rms_30hz = compute_rms_30hz(wav_path, duration_sec=duration_sec) if (wav_path and wav_path.exists()) else []

    if music_analysis_path is None or not music_analysis_path.exists():
        return AudioGrid(bpm=120.0, rms_30hz=rms_30hz)

    raw = json.loads(music_analysis_path.read_text())
    bpm = round(float(raw.get("bpm", 120.0)), 2)
    beats = [round(float(b), 3) for b in raw.get("beats", [])]
    downbeats = [round(float(d), 3) for d in raw.get("downbeats", [])]
    beat_positions = [int(p) for p in raw.get("beat_positions", [])]
    segments = [
        MusicSegment(
            label=str(s["label"]),
            start=round(float(s["start"]), 3),
            end=round(float(s["end"]), 3),
        )
        for s in raw.get("segments", [])
    ]
    downbeat_offset = round(float(downbeats[0]), 3) if downbeats else (round(float(beats[0]), 3) if beats else 0.0)
    bars_8count = derive_bars_8count(beats, downbeats, segments, duration_sec)
    return AudioGrid(
        bpm=bpm,
        downbeat_offset_sec=downbeat_offset,
        beats=beats,
        downbeats=downbeats,
        beat_positions=beat_positions,
        segments=segments,
        rms_30hz=rms_30hz,
        bars_8count=bars_8count,
    )
