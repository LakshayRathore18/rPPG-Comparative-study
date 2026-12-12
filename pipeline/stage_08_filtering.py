"""Build candidate waveforms and measure video-only spectral quality."""
from dataclasses import dataclass

import numpy as np

import config as cfg
from pipeline.stage_07a_pos import runs
from pipeline.spectral_quality import group_spectrum

MIN_RUN_SECONDS = 4.0


def select_candidate(eligible):
    """Choose Method A's candidate from the eligible video-only traces."""
    return max(eligible, key=lambda item: (item.score, item.coverage, -item.group))


@dataclass
class Candidate:
    group: int
    raw: np.ndarray
    normalized: np.ndarray
    concentration: float | None
    coverage: float
    score: float
    peak_hz: float | None

    @property
    def eligible(self):
        return self.concentration is not None


def standardize(values):
    """Standardize finite, nondegenerate samples with population standard deviation."""
    if len(values) < 2 or not np.isfinite(values).all():
        return None
    spread = values.std()
    if not np.isfinite(spread) or spread <= cfg.STD_FLOOR:
        return None
    return (values - values.mean()) / spread


def prepare_candidate(group, filtered, count, status, edge, fps):
    raw = np.asarray(filtered, dtype=float)
    valid = np.isfinite(raw) & (count > 0) & (status == "valid") & (edge >= cfg.EDGE_TRIM)
    normalized = np.full_like(raw, np.nan)
    lengths, concentrations, peaks = [], [], []
    for segment in runs(valid):
        length = segment.stop - segment.start
        if length < int(np.ceil(MIN_RUN_SECONDS * fps)):
            continue
        _, spectrum = group_spectrum(raw[segment], fps)
        if spectrum is None:
            continue
        normalized[segment] = raw[segment]
        lengths.append(length)
        concentrations.append(spectrum.concentration)
        peaks.append(spectrum.peak["peak_hz"] if not spectrum.peak["reason"] else None)
    support = np.isfinite(normalized)
    coverage = float(support.mean())
    scaled = standardize(normalized[support])
    if scaled is None:
        normalized[:] = np.nan
        return Candidate(group, raw, normalized, None, 0., 0., None)
    normalized[support] = scaled
    concentration = float(np.average(concentrations, weights=lengths))
    peak = peaks[int(np.argmax(lengths))]
    return Candidate(group, raw, normalized, concentration, coverage, concentration * coverage, peak)
