"""Gap-aware modified POS waveform extraction."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

import config as cfg


@dataclass
class Block:
    start: int
    normalized: np.ndarray
    projections: np.ndarray
    filtered: np.ndarray
    alpha: float
    pulse: np.ndarray


@dataclass
class Pulse:
    overlap_added: np.ndarray
    filtered: np.ndarray
    count: np.ndarray
    status: np.ndarray
    edge: np.ndarray
    block: Block | None
    alpha: np.ndarray | None


def runs(usable):
    indices = np.flatnonzero(usable)
    if not len(indices):
        return []
    gaps = np.flatnonzero(np.diff(indices) != 1) + 1
    return [slice(int(part[0]), int(part[-1]) + 1) for part in np.split(indices, gaps)]


def filter_sections(fps):
    projection = butter(cfg.PROJECTION_ORDER, list(cfg.BAND_HZ), btype="bandpass", fs=fps, output="sos")
    final = butter(cfg.FINAL_ORDER, cfg.BAND_HZ, btype="bandpass", fs=fps, output="sos")
    return projection, final


def postfilter(values, sos):
    result = np.full_like(values, np.nan)
    edge = np.full(len(values), -1, dtype=int)
    for run in runs(np.isfinite(values)):
        count = run.stop - run.start
        if count >= cfg.FINAL_MIN_SAMPLES:
            result[run] = sosfiltfilt(sos, values[run], padtype=cfg.FILTER_PAD_TYPE, padlen=cfg.FINAL_PADDING)
            distance = np.arange(count)
            edge[run] = np.minimum(distance, distance[::-1])
    return result, edge


def _blocks(rgb, segment, length, stride):
    blocks = np.lib.stride_tricks.sliding_window_view(rgb[segment], length, axis=0)
    blocks = blocks[::stride].swapaxes(1, 2)
    means = blocks.mean(axis=1)
    usable = (means > cfg.INTENSITY_FLOOR).all(axis=1)
    return (np.flatnonzero(usable) * stride + segment.start,
            blocks[usable] / means[usable, None, :])


def _pos_projection(normalized):
    r, g, b = np.moveaxis(normalized, -1, 0)
    return g - b, -2 * r + g + b


def _combine(projected, sign, center):
    spread = projected.std(axis=-1)
    usable = (np.isfinite(spread) & (spread > cfg.PROJECTION_FLOOR)).all(axis=0)
    alpha = spread[0, usable] / spread[1, usable]
    second = alpha[:, None] * projected[1, usable]
    pulse = projected[0, usable] + second if sign > 0 else projected[0, usable] - second
    if center:
        pulse -= pulse.mean(axis=1, keepdims=True)
    nonflat = np.isfinite(pulse).all(axis=1) & (pulse.std(axis=1) > cfg.PROJECTION_FLOOR)
    return np.flatnonzero(usable)[nonflat], alpha[nonflat], pulse[nonflat]


def extract_pos(rgb, fps, *, diagnostic_start=None):
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3 or not np.isfinite(fps) or fps <= 2 * cfg.BAND_HZ[1]:
        raise ValueError("POS needs an N × 3 RGB array and FPS above the filter Nyquist limit")
    rounded = int(np.ceil(cfg.POS_SECONDS * fps))
    length = rounded + rounded % 2
    projection, final = filter_sections(fps)
    zeros = min(np.count_nonzero(projection[:, 2] == 0), np.count_nonzero(projection[:, 5] == 0))
    padding = int(3 * (2 * len(projection) + 1 - zeros))
    observed = np.isfinite(rgb).all(axis=1)
    in_range = ((rgb >= 0) & (rgb <= 255)).all(axis=1)
    status = np.full(len(rgb), "invalid_rgb_support", dtype="<U40")
    status[observed] = "rgb_out_of_range_or_nonfinite"
    segments = runs(observed & in_range)
    combined, count = np.zeros(len(rgb)), np.zeros(len(rgb), dtype=int)
    diagnostic = None
    alphas = np.full(len(rgb), np.nan) if diagnostic_start is not None else None
    for segment in segments:
        if segment.stop - segment.start < length:
            status[segment] = "run_too_short"
            continue
        status[segment] = "no_valid_window"
        if length <= padding:
            status[segment] = "filter_padding"
            continue
        starts, normalized = _blocks(rgb, segment, length, 1)
        if not len(starts):
            continue
        raw = np.stack(_pos_projection(normalized))
        filtered = sosfiltfilt(projection, raw, axis=-1, padtype=cfg.FILTER_PAD_TYPE, padlen=padding)
        usable, alpha, pulse = _combine(filtered, 1, center=True)
        for offset, values in zip(starts[usable], pulse, strict=True):
            target = slice(offset, offset + length)
            combined[target] += values
            count[target] += 1
        if alphas is not None and len(usable):
            alphas[starts[usable]] = alpha
            for row, block_index in enumerate(usable):
                offset = int(starts[block_index])
                if diagnostic is None or abs(offset - diagnostic_start) < abs(diagnostic.start - diagnostic_start):
                    diagnostic = Block(offset, normalized[block_index].copy(), raw[:, block_index].copy(),
                                       filtered[:, block_index].copy(), float(alpha[row]), pulse[row].copy())
    combined[count == 0] = np.nan
    status[count > 0] = "valid"
    filtered, edge = postfilter(combined, final)
    return Pulse(combined, filtered, count, status, edge, diagnostic, alphas)
