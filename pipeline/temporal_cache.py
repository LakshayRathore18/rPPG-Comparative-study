"""Cache colour grouping and temporal RGB on the decoder clock."""

from time import perf_counter

import numpy as np

import config as cfg
from pipeline.stage_05_colour_grouping import calibrate, memberships
from pipeline.stage_06_temporal_rgb import build_signals

from pipeline.storage import load, numerical, seal, verify

GROUPING = "stage_05_colour_groups"
TEMPORAL = "stage_06_temporal_rgb"


def group_outputs(frames, clock, frame_area):
    centres, calibration_count = calibrate(frames, clock[:, 0])
    signals = build_signals(frames, centres, frame_area)
    counts = np.array([len(area) for _, area in frames])
    offsets = np.r_[0, counts.cumsum()]
    regions = offsets[-1]
    groups = len(centres)
    chromaticity = np.full((regions, 3), np.nan)
    soft = np.zeros((regions, groups))
    weighted = np.zeros_like(soft)
    assignment = np.full(regions, -1, dtype=int)
    numerators = np.zeros_like(signals.rgb)
    for i, ((rgb, area), base) in enumerate(zip(frames, offsets[:-1], strict=True)):
        order = np.lexsort((area, rgb[:, 2], rgb[:, 1], rgb[:, 0]))
        order = order[rgb[order].sum(axis=1) > 0]
        if not len(order):
            continue
        colours = rgb[order]
        index = base + order
        chromaticity[index] = colours / colours.sum(axis=1, keepdims=True)
        if not groups:
            continue
        weights = memberships(colours, centres)
        weighted[index] = contribution = area[order, None] * weights
        soft[index] = weights
        assignment[index] = np.argmax(weights, axis=1)
        valid = signals.valid[i]
        numerators[i, ~valid] = contribution[:, ~valid].T @ colours
        numerators[i, valid] = contribution[:, valid].T @ colours
        np.testing.assert_array_equal(contribution.sum(axis=0), signals.area[i])
    np.testing.assert_array_equal(numerators[signals.valid] / signals.area[signals.valid, None],
                                  signals.rgb[signals.valid])
    grouping = dict(centres=centres, calibration_frame_stop=np.array(calibration_count),
                    calibration_region_stop=np.array(offsets[calibration_count]), frame_region_offsets=offsets,
                    chromaticity=chromaticity, chromaticity_valid=np.isfinite(chromaticity).all(axis=1),
                    membership=soft, area_weighted_membership=weighted, dominant_group=assignment,
                    effective_group_area=signals.area, effective_region_count=signals.effective_regions,
                    measured_frame_area_fraction=signals.frame_area_fraction, excluded_pixels=signals.excluded_pixels,
                    rgb_numerators=numerators)
    return grouping, dict(rgb=signals.rgb, valid=signals.valid)


def rgb_from_grouping(grouping, frame_area):
    area = grouping["effective_group_area"]
    numerators = grouping["rgb_numerators"]
    supported = ((area >= cfg.MIN_GROUP_AREA * frame_area)
                 & (grouping["measured_frame_area_fraction"][:, None] >= cfg.MIN_FRAME_AREA)
                 & (area.shape[1] >= cfg.MIN_GROUPS))
    result = np.full_like(numerators, np.nan)
    np.divide(numerators, area[:, :, None], out=result, where=supported[:, :, None])
    return dict(rgb=result, valid=np.isfinite(result).all(axis=2))


def cache_grouping(output, frames, clock, frame_area, upstream):
    folder = output / GROUPING
    cache = folder / "grouping.npz"
    receipt = folder / "checkpoint.json"
    if receipt.exists():
        verify(receipt, upstream, [cache.name])
        return load(cache)
    began = perf_counter()
    grouping, _ = group_outputs(frames, clock, frame_area)
    numerical(cache, **grouping)
    seal(receipt, upstream, [cache], perf_counter()-began)
    return grouping


def cache_temporal(output, grouping, frame_area, upstream):
    folder = output / TEMPORAL
    cache = folder / "temporal_rgb.npz"
    receipt = folder / "checkpoint.json"
    if receipt.exists():
        verify(receipt, upstream, [cache.name])
        return load(cache)
    began = perf_counter()
    result = rgb_from_grouping(grouping, frame_area)
    numerical(cache, **result)
    seal(receipt, upstream, [cache], perf_counter()-began)
    return result
