from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .paths import SECTIONS_DIR

SR = 22050
HOP = 512
BEATS_PER_BAR = 4
BEAT_THIS_PYTHON_ENV = "BEAT_THIS_PYTHON"
BEAT_THIS_RUNNER = Path(__file__).resolve().parents[2] / "beat_this_runner.py"
STEADY_BAR_TOLERANCE = 0.05
SEGMENT_COUNT = 8
SECTION_LABEL_GROUPS = 4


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


def run_beat_this(wav_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "beats.json"
        subprocess.run([os.environ[BEAT_THIS_PYTHON_ENV], str(BEAT_THIS_RUNNER), str(wav_path), str(out)], check=True)
        data = json.loads(out.read_text())
    return {k: (np.asarray(v["beats"]), np.asarray(v["downbeats"])) for k, v in data.items()}


def beat_positions(beats: np.ndarray, downbeats: np.ndarray) -> tuple[list[int], list[int]]:
    db_idx = np.searchsorted(beats, downbeats - 1e-3)
    positions = [0] * len(beats)
    for start, end in zip(db_idx, list(db_idx[1:]) + [len(beats)]):
        for k, i in enumerate(range(start, end)):
            positions[i] = k + 1
    return positions, np.diff(db_idx).tolist()


def bpm_from_bars(downbeats: np.ndarray) -> float:
    periods = np.diff(downbeats)
    steady = periods[np.abs(periods / np.median(periods) - 1) < STEADY_BAR_TOLERANCE]
    return BEATS_PER_BAR * 60.0 / float(steady.mean())


def tempo_report(beats: np.ndarray, downbeats: np.ndarray, peak_downbeats: np.ndarray) -> dict:
    _, bar_lengths = beat_positions(beats, downbeats)
    lengths = np.asarray(bar_lengths)
    return {
        "bpm": bpm_from_bars(downbeats),
        "bpm_peak_picker": bpm_from_bars(peak_downbeats),
        "beats_per_bar_consistency": float(np.mean(lengths == BEATS_PER_BAR)),
        "beats_per_bar_histogram": {str(int(k)): int(v) for k, v in zip(*np.unique(lengths, return_counts=True))},
    }


def _named_sections(video_id: str) -> list[dict] | None:
    path = SECTIONS_DIR / f"{video_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


def analyze_music(wav_path: Path, out_path: Path) -> dict:
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    duration = len(y) / SR
    runs = run_beat_this(wav_path)
    beats, downbeats = runs["dbn"]
    if len(beats) < 2 * BEATS_PER_BAR or len(downbeats) < 3:
        raise RuntimeError(f"Too few beats detected in {wav_path}: {len(beats)}")
    positions, _ = beat_positions(beats, downbeats)
    tempo = tempo_report(beats, downbeats, runs["peaks"][1])
    beat_frames = librosa.time_to_frames(beats, sr=SR, hop_length=HOP)
    payload = {
        "method": "beat_this_dbn",
        **tempo,
        "beats": [float(b) for b in beats],
        "downbeats": [float(d) for d in downbeats],
        "beat_positions": positions,
        "segments": _named_sections(wav_path.stem) or _segments(y, beat_frames, duration),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return {"method": payload["method"], "bpm": round(tempo["bpm"], 2), "bpm_peak_picker": round(tempo["bpm_peak_picker"], 2),
            "beats": len(beats), "beats_per_bar_consistency": round(tempo["beats_per_bar_consistency"], 3),
            "segments": len(payload["segments"])}
