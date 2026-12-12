
"""Intersect finite samples for a matched comparison."""
import numpy as np


def common_support(waves, size):
    masks = [np.isfinite(wave) for wave in waves]
    return np.logical_and.reduce(masks) if masks else np.zeros(size, dtype=bool)
