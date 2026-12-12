
"""Frozen amplitude, coverage and waveform metric calculations."""
import numpy as np

import config as cfg
from evaluation.contact_ppg import reference_at
from pipeline.stage_08_filtering import MIN_RUN_SECONDS, standardize

MAX_EXPLORATORY_LAG_SECONDS = 0.50
METHODS = ("A", "B", "C", "D")


def _paired_values(prediction, reference, mask):
    return standardize(prediction[mask]), standardize(reference[mask])


def measures(prediction, reference, mask, exposure):
    x, y = _paired_values(prediction, reference, mask)
    total = exposure.sum()
    valid_time = float(exposure[mask].sum())
    correlation = rmse = mae = None
    if x is not None and y is not None:
        error = x - y
        correlation = float(np.clip(np.mean(x * y), -1., 1.))
        rmse = float(np.sqrt(np.mean(error ** 2)))
        mae = float(np.mean(np.abs(error)))
    return dict(pearson_r=correlation, standardized_rmse=rmse, standardized_mae=mae,
                valid_samples=int(mask.sum()), valid_seconds=valid_time, coverage=valid_time / float(total))


def _waveform_metrics(time, waveforms, segments, fps, primary_method):
    # Each sample owns the following decoder interval. The denominator ends at the last timestamp.
    exposure = np.diff(time, append=time[-1])
    maximum = int(MAX_EXPLORATORY_LAG_SECONDS * fps)
    shifts = sorted(range(-maximum, maximum + 1), key=lambda lag: (abs(lag), lag))
    references = {lag: reference_at(segments, time + lag / fps) for lag in shifts}
    nominal = references[0]
    nominal_support = np.isfinite(nominal)
    common_support = np.isfinite(waveforms).all(axis=1)
    lag_support = np.isfinite(np.stack(list(references.values()))).all(axis=0)
    metrics = []
    fitted_reference = np.full_like(time, np.nan)
    for method, waveform in zip(METHODS, waveforms.T, strict=True):
        support = np.isfinite(waveform)
        prediction_coverage = float(exposure[support].sum() / exposure.sum())

        def record(mode, mask, lag=0, polarity=1):
            metrics.append(dict(method=method, alignment=mode, lag_samples=lag,
                                lag_seconds=lag / fps if lag is not None else None, reference_polarity=polarity,
                                prediction_coverage=prediction_coverage) |
                           measures(waveform, references.get(lag, nominal) * (polarity or 1), mask, exposure))

        record("nominal", support & nominal_support)
        record("nominal_common_methods", common_support & nominal_support)
        shared = support & lag_support
        record("nominal_lag_search_support", shared)
        best_lag = best_polarity = None
        best_score = -1.
        x = standardize(waveform[shared])
        if x is not None and exposure[shared].sum() >= MIN_RUN_SECONDS:
            for lag, ref in references.items():
                y = standardize(ref[shared])
                if y is None:
                    continue
                score = float(np.mean(x * y))
                if abs(score) > best_score + cfg.TOLERANCE:
                    best_score = abs(score)
                    best_lag, best_polarity = lag, 1 if score >= 0 else -1
        record("exploratory_lag_polarity", shared if best_lag is not None else np.zeros_like(shared),
               best_lag, best_polarity)
        if method == primary_method and best_lag is not None:
            fitted_reference[shared] = best_polarity * references[best_lag][shared]
    return metrics, nominal, fitted_reference
