"""Standalone output of the frozen CHROM admission branch."""

import numpy as np
from scipy.signal import sosfiltfilt, windows

import config as cfg
from pipeline.stage_07a_pos import _blocks, _combine, filter_sections, postfilter, runs


def parameters(fps):
    rounded = int(np.ceil(cfg.POS_SECONDS * fps))
    length = rounded + rounded % 2
    projection, final = filter_sections(fps)
    zeros = min(np.count_nonzero(projection[:, 2] == 0), np.count_nonzero(projection[:, 5] == 0))
    padding = int(3 * (2 * len(projection) + 1 - zeros))
    return length, padding, projection, final


def extract(rgb, fps):
    """Run the CHROM branch alone, retaining the frozen trace layout."""
    length, padding, projection, final = parameters(fps)
    hann = windows.hann(length, sym=True)
    observed = np.isfinite(rgb).all(axis=1) & ((rgb >= 0) & (rgb <= 255)).all(axis=1)
    combined, weights = np.zeros(len(rgb)), np.zeros(len(rgb))
    shapes = dict(attempted_start=(), channel_means=(3,), intensity_valid=(), start=(),
                  projections=(2, length), filtered_projections=(2, length), projection_std=(2,),
                  projection_valid=(), accepted_index=(), alpha=(), window_output=(length,))
    batches = {key: [] for key in shapes}
    base = 0
    for span in runs(observed):
        if span.stop - span.start < length or length <= padding:
            continue
        attempted = np.arange(span.start, span.stop - length + 1, length // 2)
        windows_rgb = np.lib.stride_tricks.sliding_window_view(rgb[span], length, axis=0)
        means = windows_rgb[::length // 2].swapaxes(1, 2).mean(axis=1)
        starts, normalized = _blocks(rgb, span, length, length // 2)
        r, g, b = np.moveaxis(normalized, -1, 0)
        raw = np.stack((3 * r - 2 * g, 1.5 * r + g - 1.5 * b))
        filtered = (sosfiltfilt(projection, raw, axis=-1, padtype=cfg.FILTER_PAD_TYPE, padlen=padding)
                    if len(starts) else raw)
        accepted, alpha, pulses = _combine(filtered, -1, center=False)
        spread = filtered.std(axis=-1).T
        batch = dict(attempted_start=attempted, channel_means=means, intensity_valid=np.isin(attempted, starts),
                     start=starts, projections=raw.swapaxes(0, 1), filtered_projections=filtered.swapaxes(0, 1),
                     projection_std=spread,
                     projection_valid=(np.isfinite(spread) & (spread > cfg.PROJECTION_FLOOR)).all(axis=1),
                     accepted_index=accepted + base, alpha=alpha, window_output=pulses)
        for key, values in batch.items():
            batches[key].append(values)
        base += len(starts)
        for start, pulse in zip(starts[accepted], pulses, strict=True):
            target = slice(start, start + length)
            combined[target] += pulse * hann
            weights[target] += hann
    dtypes = dict(attempted_start=int, start=int, accepted_index=int, intensity_valid=bool, projection_valid=bool)
    traces = {key: np.concatenate(batches[key]) if batches[key] else np.empty((0, *shape), dtypes.get(key, float))
              for key, shape in shapes.items()}
    combined[weights <= 0] = np.nan
    filtered, edge = postfilter(combined, final)
    return traces | dict(admission_overlap_added=combined, admission_weight=weights,
                         admission_filtered=filtered, admission_edge=edge)


def candidate_fields(traces, length):
    weight = traces["admission_weight"]
    count = np.zeros(len(weight), dtype=int)
    starts = traces["start"][traces["accepted_index"]]
    positive = windows.hann(length, sym=True) > 0
    for start in starts:
        count[start:start + length] += positive
    np.testing.assert_array_equal(count > 0, weight > 0)
    return dict(filtered=traces["admission_filtered"], count=count,
                status=np.where(count > 0, "valid", "missing"), edge=traces["admission_edge"])
