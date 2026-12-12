
"""Parse and filter the original contact rows on their recorded clock."""
from collections import defaultdict
from math import fsum

import numpy as np
from scipy.signal import sosfiltfilt

import config as cfg
from pipeline.stage_07a_pos import filter_sections, runs


def parse_reference(text):
    lines = text.splitlines()
    if len(lines) != 3:
        raise ValueError("Expected three whitespace-delimited numeric rows")
    waveform, unused_hr, timestamps = [np.array([float(token) for token in row.split()]) for row in lines]
    if len(waveform) < 2 or not len(waveform) == len(unused_hr) == len(timestamps):
        raise ValueError("Reference rows must be equal in length with at least two samples")
    if (not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0) or
            timestamps[-1] <= timestamps[0]):
        raise ValueError("Reference timestamps must be finite, nondecreasing and span a positive interval")
    cadence = np.median(np.diff(np.unique(timestamps)))
    if not cfg.REFERENCE_CADENCE[0] <= cadence <= cfg.REFERENCE_CADENCE[1]:
        raise ValueError("Reference timestamps must be in seconds with a supported median cadence")
    samples = defaultdict(list)
    for time, value in zip(timestamps - timestamps[0], waveform, strict=True):
        samples[time].append(value)
    clock = np.array(list(samples))
    values = np.array([fsum(group) / len(group) if np.isfinite(group).all() else np.nan
                       for group in samples.values()])
    fs = float(1 / np.median(np.diff(clock)))
    metadata = dict(contact_origin_seconds=float(timestamps[0]), contact_samples=len(timestamps),
                    duplicate_excess_samples=len(timestamps) - len(clock), resample_hz=fs)
    return clock, values, fs, metadata


def prepare_reference(clock, values, fs, video_fps):
    """Filter gap-separated runs on the median contact cadence before downsampling."""
    _, sections = filter_sections(fs)
    maximum_gap = min(cfg.REFERENCE_MAX_GAP, 3 / fs)
    guard = int(np.ceil(cfg.EDGE_TRIM * fs / video_fps))
    segments = []
    for run in runs(np.isfinite(values)):
        times, samples = clock[run], values[run]
        breaks = np.flatnonzero(np.diff(times) > maximum_gap) + 1
        for span, raw in zip(np.split(times, breaks), np.split(samples, breaks), strict=True):
            uniform = span[0] + np.arange(int(np.floor((span[-1] - span[0]) * fs)) + 1) / fs
            uniform = uniform[uniform <= span[-1]]
            if len(uniform) <= max(cfg.FINAL_PADDING, 2 * guard + 1):
                continue
            sampled = np.interp(uniform, span, raw)
            filtered = sosfiltfilt(sections, sampled, padtype=cfg.FILTER_PAD_TYPE, padlen=cfg.FINAL_PADDING)
            interior = slice(guard, len(uniform) - guard)
            segments.append((uniform[interior], filtered[interior]))
    return segments, maximum_gap, guard


def reference_at(segments, query):
    aligned = np.full(len(query), np.nan)
    for time, samples in segments:
        valid = (query >= time[0]) & (query <= time[-1])
        aligned[valid] = np.interp(query[valid], time, samples)
    return aligned
