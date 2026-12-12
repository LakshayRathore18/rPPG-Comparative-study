
"""Evaluate frozen predictions under four reference alignment conditions."""
import numpy as np

import config as cfg
from evaluation.beat_metrics import detect, evaluate_beats
from evaluation.contact_ppg import reference_at
from evaluation.waveform_metrics import MAX_EXPLORATORY_LAG_SECONDS, measures
from pipeline.stage_08_filtering import MIN_RUN_SECONDS, standardize

NOMINAL = "nominal"
FITTED = "exploratory_lag_polarity"
LAG_ZERO = "nominal_lag_search_support"
POLARITY_ONLY = "zero_lag_best_sign"
MODES = (NOMINAL, LAG_ZERO, POLARITY_ONLY, FITTED)
MEASURES = ("pearson_r", "absolute_pearson_r", "standardized_mae", "standardized_mse", "standardized_rmse",
            "precision", "recall", "f1", "ibi_mae_ms", "coverage")


REVERSED = "zero_lag_reversed"
LAG_ONLY = "exploratory_lag_only"
CONDITIONS = (NOMINAL, REVERSED, LAG_ONLY, FITTED)
METRICS = (*MEASURES, "prediction_coverage", "valid_samples", "valid_seconds", "lag_samples", "lag_seconds",
           "reference_polarity", "prediction_beats", "reference_beats", "matched_beats", "ibi_pairs")


def reference_segments(contact):
    offsets = contact["preprocessed_run_offsets"]
    return [(contact["preprocessed_contact_time"][a:b], contact["preprocessed_contact"][a:b])
            for a, b in zip(offsets[:-1], offsets[1:], strict=True)]


def lag_grid(time, segments, fps):
    maximum = int(MAX_EXPLORATORY_LAG_SECONDS * fps)
    shifts = np.arange(-maximum, maximum + 1)
    reference = np.stack([reference_at(segments, time + int(shift) / fps) for shift in shifts])
    return shifts, reference, np.diff(time, append=time[-1])


def beat_metrics(time, wave, reference, fps, mask, lag, detail=None):
    stats, events, intervals, predicted, prediction_cycles, reference_cycles = evaluate_beats(
        time, wave, reference, fps, mask, detect(np.where(mask, reference, np.nan), fps), lag)
    if detail is not None:
        detail.update(prediction_beats=predicted, reference_beats=detect(np.where(mask, reference, np.nan), fps),
                      matched_beat_times=np.array([(event["prediction_seconds"], event["reference_aligned_seconds"])
                          for event in events if event["status"] == "matched"], dtype=float).reshape(-1, 2),
                      matched_ibi=np.array([[row[k] for k in ("time_seconds", "prediction_ibi_ms",
                          "reference_ibi_ms", "absolute_error_ms")] for row in intervals], dtype=float).reshape(-1, 4),
                      prediction_cycles=prediction_cycles, reference_cycles=reference_cycles)
    return stats


def extra_metrics(stats):
    r, rmse = stats["pearson_r"], stats["standardized_rmse"]
    return stats | dict(absolute_pearson_r=abs(r) if r is not None else None,
                        standardized_mse=rmse ** 2 if rmse is not None else None)


def ranks(results, mode, metric):
    available = [(group, stats[mode][metric]) for group, stats in results.items() if stats[mode][metric] is not None]
    return [group for group, _ in sorted(available, key=lambda item: (-item[1], item[0]))]


def best_lag(shifts, curve, *, allow_reversal):
    """Use the frozen lag tie order and tolerance for either objective."""
    best_index, best_score = None, -np.inf
    for index in sorted(range(len(shifts)), key=lambda i: (abs(shifts[i]), shifts[i])):
        score = abs(curve[index]) if allow_reversal else curve[index]
        if np.isfinite(score) and score > best_score + cfg.TOLERANCE:
            best_index, best_score = index, score
    return best_index


class Evaluation:
    def __init__(self, time, fps, grid):
        self.time, self.fps = time, fps
        self.shifts, self.references, self.exposure = grid
        self.zero = int(np.flatnonzero(self.shifts == 0)[0])
        self.lag_support = np.isfinite(self.references).all(axis=0)

    def score(self, wave, video_support, archived=None, details=None):
        """Keep the video waveform fixed and vary only contact timing or polarity."""
        finite = video_support & np.isfinite(wave)
        nominal = finite & np.isfinite(self.references[self.zero])
        shared = finite & self.lag_support
        prediction_coverage = float(self.exposure[finite].sum() / self.exposure.sum())
        x = standardize(wave[shared])
        curve = np.full(len(self.shifts), np.nan)
        if x is not None and self.exposure[shared].sum() >= MIN_RUN_SECONDS:
            for index, ref in enumerate(self.references):
                y = standardize(ref[shared])
                if y is not None:
                    curve[index] = np.mean(x * y)
        timing = best_lag(self.shifts, curve, allow_reversal=False)
        fitted = best_lag(self.shifts, curve, allow_reversal=True)
        sign = None if fitted is None else -1 if curve[fitted] < 0 else 1
        modes = ((NOMINAL, self.zero, 1, nominal), (REVERSED, self.zero, -1, nominal),
                 (LAG_ONLY, timing, 1, shared), (FITTED, fitted, sign, shared))
        results = {}
        for mode, index, polarity, mask in modes:
            lag = None if index is None else int(self.shifts[index])
            seconds = None if lag is None else lag / self.fps
            if index is None:
                mask = np.zeros_like(mask)
                ref = np.full_like(wave, np.nan)
            else:
                ref = self.references[index] * polarity
            stats = extra_metrics(measures(wave, ref, mask, self.exposure)) | dict(
                prediction_coverage=prediction_coverage, lag_samples=lag, lag_seconds=seconds,
                reference_polarity=polarity if lag is not None else None)
            if archived and mode in archived:
                old = archived[mode]
                for key, value in stats.items():
                    expected = old[key]
                    if value is None or expected is None:
                        if value != expected:
                            raise ValueError(f"Frozen {mode} parity failed for {key}: {value} / {expected}")
                    else:
                        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12, err_msg=f"{mode} {key}")
                results[mode] = {key: old[key] for key in METRICS}
            else:
                beats = beat_metrics(self.time, wave, ref, self.fps, mask, seconds or 0.)
                results[mode] = {key: (stats | beats)[key] for key in METRICS}
            if details is not None:
                pair = np.full((len(wave), 2), np.nan)
                for column, series in enumerate((wave, ref)):
                    scaled = standardize(series[mask])
                    if scaled is not None:
                        pair[mask, column] = scaled
                details[f"{mode}__standardized_pair"] = pair
                details[f"{mode}__support"] = mask
        if details is not None:
            details.update(lag_r=curve, lag_search_support=shared)
        return results
