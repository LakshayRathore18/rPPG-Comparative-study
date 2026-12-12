"""Independent full-frame SLIC and four-connected label canonicalization."""
from math import sqrt

import cv2
import numpy as np

import config as cfg


def connected_labels(labels):
    """Split disconnected components in original label order."""
    original, inverse = np.unique(labels, return_inverse=True)
    canonical = inverse.reshape(labels.shape).astype(np.int32)
    flat = canonical.ravel()
    ys, xs = np.indices(labels.shape)
    xmin = np.full(len(original), labels.shape[1], dtype=int)
    ymin = np.full(len(original), labels.shape[0], dtype=int)
    xmax = np.full(len(original), -1, dtype=int)
    ymax = np.full(len(original), -1, dtype=int)
    np.minimum.at(xmin, flat, xs.ravel())
    np.minimum.at(ymin, flat, ys.ravel())
    np.maximum.at(xmax, flat, xs.ravel())
    np.maximum.at(ymax, flat, ys.ravel())
    result = np.full(labels.shape, -1, dtype=np.int32)
    next_id = 0
    for local in range(len(original)):
        window = np.s_[ymin[local]:ymax[local] + 1, xmin[local]:xmax[local] + 1]
        mask = np.ascontiguousarray(canonical[window] == local, dtype=np.uint8)
        count, components = cv2.connectedComponents(mask, connectivity=4)
        view = result[window]
        for component in range(1, count):
            view[components == component] = next_id
            next_id += 1
    if np.any(result < 0):
        raise RuntimeError("Component labeling left unassigned pixels")
    return result


def segment_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or min(frame.shape[:2]) < 2):
        raise ValueError("Expected an H × W × 3 uint8 BGR frame")
    height, width = frame.shape[:2]
    region_size = max(2, round(sqrt(height * width / cfg.SLIC_TARGET)))
    if height * width < cfg.SLIC_TARGET or region_size > min(height, width):
        raise ValueError("Frame dimensions are incompatible with the frozen SLIC target")
    if not hasattr(getattr(cv2, "ximgproc", None), "createSuperpixelSLIC"):
        raise RuntimeError("OpenCV contrib SLIC is required")
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    slic = cv2.ximgproc.createSuperpixelSLIC(lab, algorithm=cv2.ximgproc.SLIC,
                                           region_size=region_size, ruler=cfg.SLIC_COMPACTNESS)
    slic.iterate(cfg.SLIC_ITERATIONS)
    slic.enforceLabelConnectivity(min_element_size=cfg.SLIC_MIN_ELEMENT_PERCENT)
    return connected_labels(slic.getLabels()), region_size


def boundary_overlay(frame, labels):
    mask = np.zeros(labels.shape, dtype=bool)
    horizontal = labels[:, 1:] != labels[:, :-1]
    vertical = labels[1:, :] != labels[:-1, :]
    mask[:, 1:] |= horizontal
    mask[:, :-1] |= horizontal
    mask[1:, :] |= vertical
    mask[:-1, :] |= vertical
    overlay = frame.copy()
    overlay[mask] = (0, 255, 0)
    return overlay
