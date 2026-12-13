"""Three ways to summarize a single 12-lead ECG at 250 Hz."""

from dataclasses import dataclass

import numpy as np

from .features import _waveform_and_landmarks


@dataclass(frozen=True)
class Beat:
    before: float
    after: float
    similarity: float
    # Keep the three R-peak locations for inspection, never for ranking.
    peaks: tuple[int, int, int]

    def vector(self) -> np.ndarray:
        return np.array([self.before, self.after, self.similarity])


def describe_beat(
    peaks: np.ndarray, trajectory: np.ndarray, *, typical: bool = False
) -> Beat | None:
    """Select by incoming interval, requiring a measured following interval."""
    if len(peaks) < 3:
        return None
    rr = np.diff(peaks)
    median_rr = np.median(rr)
    # The control changes only the choice of beat. Ties go to the first beat.
    cost = np.abs(rr[:-1] - median_rr) if typical else rr[:-1]
    i = 1 + int(np.argmin(cost))

    # Same -80 to +100 ms window as the alignment step in the full extractor.
    centers = peaks[(peaks >= 20) & (peaks + 25 <= len(trajectory))]
    if len(centers) < 3 or peaks[i] not in centers:
        return None
    beats = trajectory[centers[:, None] + np.arange(-20, 25)]
    reference = np.median(beats, axis=0).ravel()
    candidate = trajectory[peaks[i] - 20 : peaks[i] + 25].ravel()
    norm = np.linalg.norm(candidate) * np.linalg.norm(reference)
    if norm == 0:
        return None
    return Beat(
        float(rr[i - 1] / median_rr),
        float(rr[i] / median_rr),
        float(candidate @ reference / norm),
        tuple(map(int, peaks[i - 1 : i + 2])),
    )


def describe_rhythm(peaks: np.ndarray) -> np.ndarray:
    """Interval spread, size of successive changes, fraction changing by >50 ms."""
    if len(peaks) < 3:
        return np.full(3, np.nan)
    rr = np.diff(peaks) * 4.0  # ms
    changes = np.diff(rr)
    median = np.median(rr)
    return np.array(
        [
            np.ptp(np.percentile(rr, [25, 75])) / median,
            np.sqrt(np.mean(changes**2)) / median,
            np.mean(np.abs(changes) > 50),
        ]
    )


def describe_qrs(qrs: np.ndarray) -> np.ndarray:
    """Width in 100 ms units and signed terminal deflection in V1 and V6."""
    # Both endpoints are included. Average the ten samples just before offset.
    chest = qrs[:, [6, 11]]
    scale = np.maximum(np.max(np.abs(chest), axis=0), 1e-8)
    terminal = np.mean(chest[-11:-1], axis=0) / scale
    return np.array([(len(qrs) - 1) / 25, *terminal])


@dataclass(frozen=True)
class Measurements:
    early: Beat | None
    typical: Beat | None
    rhythm: np.ndarray
    qrs: np.ndarray
    median_rr: float
    waveform: np.ndarray


def measure_ecg(ecg: np.ndarray) -> Measurements:
    """Use the same peak detector for every search, including the large control."""
    waveform, peaks, trajectory, qrs = _waveform_and_landmarks(ecg, fs=250.0)
    return Measurements(
        describe_beat(peaks, trajectory),
        describe_beat(peaks, trajectory, typical=True),
        describe_rhythm(peaks),
        describe_qrs(qrs),
        float(np.median(np.diff(peaks))) if len(peaks) >= 3 else np.nan,
        waveform,
    )
