"""Assemble native-time group RGB arrays with missingness intact."""
from dataclasses import dataclass

import numpy as np

from .stage_05_colour_grouping import pool


@dataclass
class TemporalSignals:
    rgb: np.ndarray
    area: np.ndarray
    effective_regions: np.ndarray
    frame_area_fraction: np.ndarray
    excluded_pixels: np.ndarray

    @property
    def valid(self):
        return np.isfinite(self.rgb).all(axis=2)


def build_signals(frames, centres, frame_area):
    pooled = [pool(rgb, area, centres, frame_area) for rgb, area in frames]
    return TemporalSignals(*(np.asarray(column) for column in zip(*pooled, strict=True)))
