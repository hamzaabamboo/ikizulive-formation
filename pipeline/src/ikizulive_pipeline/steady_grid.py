from __future__ import annotations

import numpy as np

BEATS_PER_BAR = 4
BEATS_PER_COUNT = 8
SHORTEST_BAR = 2
SAMPLE_RATE = 22050
HOP = 64
STEP = HOP / SAMPLE_RATE
ENVELOPE_LEAD_SEC = 0.007
QUIET_SHARE = 0.06
QUIET_BLOCK_SEC = 0.5
TAIL_SEC = 25.0


def onset_envelope(audio: np.ndarray) -> np.ndarray:
    import librosa

    loud = np.log1p(20 * np.abs(librosa.stft(audio, n_fft=512, hop_length=HOP)))
    return np.maximum(loud[:, 2:] - loud[:, :-2], 0)[1:].mean(0)


def envelope_at(envelope: np.ndarray, times: np.ndarray) -> np.ndarray:
    return np.interp((np.asarray(times) - ENVELOPE_LEAD_SEC) / STEP - 1, np.arange(len(envelope)), envelope)


def fit_phase(envelope: np.ndarray, detected: np.ndarray, bpm: float, start: float, stop: float) -> float:
    period = 60.0 / bpm
    steps = np.arange(int(start / period), int(stop / period))
    lags = np.arange(0, period, 0.001)
    phase = lags[int(np.argmax([envelope_at(envelope, steps * period + lag).mean() for lag in lags]))]
    inside = detected[(detected >= start) & (detected < stop)]
    offset = (inside - phase) / period
    if np.median(np.abs(offset - np.round(offset))) > 0.25:
        phase = (phase + period / 2) % period
        fine = np.arange(-0.03, 0.03, 0.001)
        phase += fine[int(np.argmax([envelope_at(envelope, steps * period + phase + lag).mean() for lag in fine]))]
    return float(phase % period)


def music_end(audio: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    block = int(QUIET_BLOCK_SEC * rate)
    count = len(audio) // block
    loud = np.sqrt((audio[:count * block].reshape(count, block) ** 2).mean(1))
    quiet = loud < QUIET_SHARE * loud.max()
    first = max(0, count - int(TAIL_SEC / QUIET_BLOCK_SEC))
    runs = [i for i in range(first + 1, count) if quiet[i] and not quiet[i - 1]]
    return runs[-1] * QUIET_BLOCK_SEC if runs else count * QUIET_BLOCK_SEC


def main_downbeat(index: np.ndarray) -> int:
    return int(np.bincount(index[index >= 0] % BEATS_PER_BAR, minlength=BEATS_PER_BAR).argmax())


def build_grid(bpm: float, phase: float, detected_downbeats: np.ndarray, sections: list[dict], end: float,
               restart_sec: tuple = (), carry_sec: tuple = ()) -> dict:
    period = 60.0 / bpm
    last = int(np.floor((end - phase) / period)) + 1
    beat_at = lambda t: round((t - phase) / period)
    time = lambda i: round(float(phase + i * period), 4)
    restarts = sorted(beat_at(t) for t in restart_sec)
    index = np.round((np.asarray(detected_downbeats) - phase) / period).astype(int)
    opening = index[index < restarts[0]] if restarts else index
    runs = [main_downbeat(opening), *restarts, last]
    downbeats = [i for a, b in zip(runs, runs[1:]) for i in range(a, b, BEATS_PER_BAR) if i == a or b - i >= SHORTEST_BAR]
    nearest = lambda t: min(downbeats, key=lambda i: abs(phase + i * period - t))
    starts = [nearest(s["start"]) for s in sections[1:]]
    snapped = [dict(s) for s in sections]
    for before, after, at in zip(snapped, snapped[1:], starts):
        before["end"] = after["start"] = time(at)

    carried = {nearest(t) for t in carry_sec}
    edges = sorted(({i for i in starts if i < last} - carried) | set(restarts))
    first = edges[0] if edges else runs[0]
    lead = list(range(first, runs[0] - 1, -BEATS_PER_COUNT))[::-1]
    if lead[0] > runs[0]:
        lead.insert(0, runs[0])
    counts = sorted(set(lead) | {i for a, b in zip(edges, edges[1:] + [last]) for i in range(a, b, BEATS_PER_COUNT)
                                 if i == a or b - i >= SHORTEST_BAR})
    label = lambda t: next((s["label"] for s in snapped if s["start"] <= t < s["end"]), snapped[-1]["label"]) if snapped else None
    bars = [{"index": n + 1, "start_sec": time(i), "end_sec": time(j), "label": label((time(i) + time(j)) / 2)}
            for n, (i, j) in enumerate(zip(counts, counts[1:] + [last]))]
    return {
        "bpm": bpm,
        "downbeat_offset_sec": time(runs[0]),
        "beats": [time(i) for i in range(last)],
        "downbeats": [time(i) for i in downbeats],
        "segments": snapped,
        "bars_8count": bars,
    }
