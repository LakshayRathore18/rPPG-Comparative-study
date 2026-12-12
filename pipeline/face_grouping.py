
"""Frozen crop-local pooling and membership statistics."""
import numpy as np

import config as cfg
from pipeline.stage_05_colour_grouping import calibrate, memberships, pool


def group_roi(frames, clock, roi_area):
    centres, calibration_stop = calibrate(frames, clock[:, 0])
    if len(centres) != cfg.CENTRE_COUNT:
        raise ValueError(f"Frozen calibration returned {len(centres)} of {cfg.CENTRE_COUNT} colour groups")
    counts = np.array([len(area) for _, area in frames])
    offsets = np.r_[0, counts.cumsum()]
    weights = np.zeros((offsets[-1], len(centres)))
    dominant = np.full(offsets[-1], -1, dtype=int)
    pooled = []
    for (rgb, area), pixels, first, last in zip(frames, roi_area, offsets[:-1], offsets[1:], strict=True):
        # The crop is the input image to frozen pooling. An absent crop contributes no regions or RGB.
        pooled.append(pool(rgb, area, centres, max(1, pixels)))
        valid = rgb.sum(axis=1) > 0
        soft = memberships(rgb[valid], centres)
        weights[first:last][valid] = soft
        dominant[first:last][valid] = soft.argmax(axis=1)
    rgb, area, effective, valid_fraction, excluded = map(np.asarray, zip(*pooled, strict=True))
    region_area = np.concatenate([area for _, area in frames])
    grouping = dict(centres=centres, calibration_frame_stop=np.array(calibration_stop),
                    frame_region_offsets=offsets, membership=weights, dominant_group=dominant,
                    area_weighted_membership=region_area[:, None] * weights, effective_group_area=area,
                    effective_region_count=effective, measured_frame_area_fraction=valid_fraction,
                    excluded_pixels=excluded)
    return grouping, dict(rgb=rgb, valid=np.isfinite(rgb).all(axis=2))
