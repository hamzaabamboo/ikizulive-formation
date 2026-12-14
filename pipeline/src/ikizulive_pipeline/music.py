from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

SR = 22050
HOP = 512
BEATS_PER_BAR = 4
SEGMENT_COUNT = 8
SECTION_LABEL_GROUPS = 4


def _downbeat_phase(onset_env: np.ndarray, beat_frames: np.ndarray) -> int:
    strengths = [float(np.mean(onset_env[beat_frames[p::BEATS_PER_BAR]])) for p in range(BEATS_PER_BAR)]
    return int(np.argmax(strengths))


def _segments(y: np.ndarray, beat_frames: np.ndarray, duration: float) -> list[dict]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=13)
    feats = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1)])
    sync = librosa.util.sync(feats, beat_frames, aggregate=np.median)
    k = min(SEGMENT_COUNT, max(2, sync.shape[1] // 8))
    bounds = librosa.segment.agglomerative(sync, k)
    frames = np.concatenate([[0], beat_frames[np.clip(bounds[1:], 0, len(beat_frames) - 1)]])
    edges = list(librosa.frames_to_time(frames, sr=SR, hop_length=HOP)) + [duration]
    means = np.stack([
        sync[:, bounds[i]: (bounds[i + 1] if i + 1 < len(bounds) else sync.shape[1])].mean(axis=1)
        for i in range(len(bounds))
    ])
    groups = fcluster(linkage(means, "average"), t=min(SECTION_LABEL_GROUPS, len(means)), criterion="maxclust")
    letters: dict[int, str] = {}
    segments = []
    for i, g in enumerate(groups):
        letters.setdefault(int(g), chr(ord("A") + len(letters)))
        segments.append({"label": letters[int(g)], "start": float(edges[i]), "end": float(edges[i + 1])})
    return segments


def analyze_music(wav_path: Path, out_path: Path) -> dict:
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    duration = len(y) / SR
    onset_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=SR, hop_length=HOP)
    beat_frames = np.asarray(beat_frames, dtype=int)
    if len(beat_frames) < 2 * BEATS_PER_BAR:
        raise RuntimeError(f"Too few beats detected in {wav_path}: {len(beat_frames)}")
    phase = _downbeat_phase(onset_env, beat_frames)
    beats = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)
    positions = [((i - phase) % BEATS_PER_BAR) + 1 for i in range(len(beats))]
    payload = {
        "method": "librosa",
        "bpm": float(np.atleast_1d(tempo)[0]),
        "beats": [float(b) for b in beats],
        "downbeats": [float(b) for b, p in zip(beats, positions) if p == 1],
        "beat_positions": positions,
        "segments": _segments(y, beat_frames, duration),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return {"method": "librosa", "bpm": payload["bpm"], "beats": len(beats), "segments": len(payload["segments"])}
