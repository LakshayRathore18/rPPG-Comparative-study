"""Deterministic area-weighted chromaticity prototypes and soft pooling."""
import numpy as np

import config as cfg


def sorted_rows(rgb, area):
    order = np.lexsort((area, rgb[:, 2], rgb[:, 1], rgb[:, 0]))
    return rgb[order], area[order]


def distance(q, centres):
    return np.sum((q[:, None] - centres[None, :]) ** 2, axis=2)


def fit_centres(rgb, area):
    rgb, area = sorted_rows(rgb, area)
    if not len(rgb):
        return np.empty((0, 3))
    q = rgb / rgb.sum(axis=1, keepdims=True)
    q, area = sorted_rows(q, area)
    centres = np.average(q, axis=0, weights=area)[None, :]
    while len(centres) < cfg.CENTRE_COUNT:
        nearest = distance(q, centres).min(axis=1)
        farthest = np.argmax(nearest)
        if nearest[farthest] == 0:
            break
        centres = np.vstack((centres, q[farthest]))
    for _ in range(cfg.FIT_ITERATIONS):
        assigned = np.argmin(distance(q, centres), axis=1)
        mass = np.bincount(assigned, weights=area, minlength=len(centres))
        occupied = mass > 0
        means = np.column_stack([np.bincount(assigned, weights=area * c, minlength=len(centres))
                                 for c in q.T])[occupied] / mass[occupied, None]
        displacement = np.linalg.norm(centres[occupied] - means, axis=1).max()
        centres = np.unique(means, axis=0)
        if occupied.all() and len(centres) == len(means) and displacement <= cfg.FIT_TOLERANCE:
            break
    while len(centres):
        occupied = np.unique(np.argmin(distance(q, centres), axis=1))
        if len(occupied) == len(centres):
            break
        centres = centres[occupied]
    return centres


def calibrate(frames, decoder_seconds):
    count = int(np.searchsorted(decoder_seconds, decoder_seconds[0] + cfg.CALIBRATION_SECONDS))
    rgb = np.concatenate([item[0] for item in frames[:count]])
    area = np.concatenate([item[1] for item in frames[:count]])
    positive = rgb.sum(axis=1) > 0
    return fit_centres(rgb[positive], area[positive]), count


def memberships(rgb, centres):
    """Soft weights for positive-intensity rows in their original row order."""
    if not len(centres):
        return np.empty((len(rgb), 0))
    sums = rgb.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Chromaticity requires positive intensity")
    distances = distance(rgb / sums, centres)
    shifted = distances - distances.min(axis=1, keepdims=True)
    weights = np.exp(-shifted / (2 * cfg.SIGMA ** 2))
    return weights / weights.sum(axis=1, keepdims=True)


def pool(rgb, area, centres, frame_area):
    rgb, area = sorted_rows(rgb, area)
    valid_area = area.sum()
    positive = rgb.sum(axis=1) > 0
    rgb, area = rgb[positive], area[positive]
    n_groups = len(centres)
    mass = np.zeros(n_groups)
    effective = np.zeros(n_groups)
    trace = np.full((n_groups, 3), np.nan)
    excluded = valid_area - area.sum()
    if len(rgb) and n_groups:
        weights = area[:, None] * memberships(rgb, centres)
        mass = weights.sum(axis=0)
        squared = (weights ** 2).sum(axis=0)
        np.divide(mass ** 2, squared, out=effective, where=squared > 0)
        supported = mass >= cfg.MIN_GROUP_AREA * frame_area
        if valid_area >= cfg.MIN_FRAME_AREA * frame_area and n_groups >= cfg.MIN_GROUPS:
            trace[supported] = (weights[:, supported].T @ rgb) / mass[supported, None]
    return trace, mass, effective, valid_area / frame_area, excluded
