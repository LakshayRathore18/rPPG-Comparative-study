"""Float64 RGB reduction on the original BGR pixels."""
import numpy as np

import config as cfg


def reduce_rgb(frame, labels):
    """Return area, RGB and maximum conservation error for contiguous local IDs."""
    if (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or
            labels.ndim != 2 or labels.shape != frame.shape[:2] or not labels.size or
            not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0)):
        raise ValueError("Expected matching uint8 BGR pixels and a complete integer partition")
    ids, inverse, area = np.unique(labels, return_inverse=True, return_counts=True)
    if not np.array_equal(ids, np.arange(len(ids))) or area.sum() != labels.size:
        raise ValueError("Expected contiguous zero-based IDs and complete area")
    pixels = frame.reshape(-1, 3)
    rgb = np.column_stack([
        np.bincount(inverse.ravel(), weights=pixels[:, c].astype(np.float64), minlength=len(ids)) / area
        for c in (2, 1, 0)
    ])
    direct = frame.mean(axis=(0, 1), dtype=np.float64)[::-1]
    error = float(np.max(np.abs(np.average(rgb, axis=0, weights=area) - direct)))
    if error > cfg.RGB_ATOL:
        raise ValueError(f"RGB conservation failed: {error}")
    return area, rgb, error
