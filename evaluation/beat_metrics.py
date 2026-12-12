"""Fixed peak protocol and monotone one-to-one matching on shared support."""
import numpy as np
from scipy.signal import find_peaks

from pipeline.stage_07a_pos import runs
from pipeline.stage_08_filtering import standardize


TOLERANCE = .15
PROMINENCE = .35
MIN_DISTANCE = .30
MAX_CYCLE_SECONDS = 1.50
MIN_CYCLES = 5
PHASE = np.linspace(0, 1, 101)


def detect(values, fps):
    detected = []
    for span in runs(np.isfinite(values)):
        scaled = standardize(values[span])
        if scaled is None:
            continue
        peaks, _ = find_peaks(scaled, distance=int(np.ceil(MIN_DISTANCE * fps)), prominence=PROMINENCE)
        detected.extend(peaks + span.start)
    return np.array(detected, dtype=int)


def match(predicted, reference, tolerance=TOLERANCE):
    """Maximize match count, then minimize total absolute error, in time order."""
    n, m = len(predicted), len(reference)
    scores = np.zeros((n + 1, m + 1))
    move = np.zeros((n + 1, m + 1), dtype=np.uint8)
    reward = (min(n, m) + 1) * (tolerance + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            error = abs(predicted[i - 1] - reference[j - 1])
            candidates = (scores[i - 1, j], scores[i, j - 1],
                          scores[i - 1, j - 1] + reward - error if error <= tolerance else -np.inf)
            choice = max(range(3), key=candidates.__getitem__)
            scores[i, j] = candidates[choice]
            move[i, j] = choice
    pairs = []
    i, j = n, m
    while i and j:
        direction = move[i, j]
        if direction == 2:
            pairs.append((i - 1, j - 1))
        i -= direction != 1
        j -= direction != 0
    return pairs[::-1]


def _cycle(values):
    amplitude = np.ptp(values)
    if amplitude <= 1e-12:
        return None
    return np.interp(PHASE, np.linspace(0, 1, len(values)), (values - min(values)) / amplitude)


def evaluate_beats(time, prediction, reference, fps, mask, reference_peaks, lag=0.):
    predicted_peaks = detect(np.where(mask, prediction, np.nan), fps)
    reference_times = time[reference_peaks] + lag
    run_id = np.full(len(time), -1)
    pairs = []
    for index, span in enumerate(runs(mask)):
        run_id[span] = index
        pred_idx = np.flatnonzero(run_id[predicted_peaks] == index)
        ref_idx = np.flatnonzero(run_id[reference_peaks] == index)
        pairs.extend((pred_idx[i], ref_idx[j]) for i, j in match(
            time[predicted_peaks[pred_idx]], time[reference_peaks[ref_idx]]))
    pred_matched = dict(pairs)
    ref_matched = {j for _, j in pairs}
    events = []
    for i, p in enumerate(predicted_peaks):
        j = pred_matched.get(i)
        events.append(dict(status="matched" if j is not None else "unmatched_prediction",
                           prediction_seconds=time[p], reference_seconds=reference_times[j] if j is not None else None,
                           reference_aligned_seconds=time[reference_peaks[j]] if j is not None else None))
    events.extend(dict(status="unmatched_reference", prediction_seconds=None,
                       reference_seconds=reference_times[j], reference_aligned_seconds=time[r])
                  for j, r in enumerate(reference_peaks) if j not in ref_matched)
    ibi, pred_cycles, ref_cycles = [], [], []
    for (i, j), (next_i, next_j) in zip(pairs, pairs[1:]):
        p, q = predicted_peaks[[i, next_i]]
        r, s = reference_peaks[[j, next_j]]
        if next_i != i + 1 or next_j != j + 1 or run_id[p] != run_id[q]:
            continue
        x, y = time[q] - time[p], time[s] - time[r]
        if min(x, y) + 1e-9 < MIN_DISTANCE or max(x, y) > MAX_CYCLE_SECONDS:
            continue
        ibi.append(dict(time_seconds=time[q], prediction_ibi_ms=1000 * x, reference_ibi_ms=1000 * y,
                        absolute_error_ms=1000 * abs(x - y)))
        pred_cycle, ref_cycle = _cycle(prediction[p:q + 1]), _cycle(reference[r:s + 1])
        if pred_cycle is not None and ref_cycle is not None:
            pred_cycles.append(pred_cycle)
            ref_cycles.append(ref_cycle)
    n, m, tp = len(predicted_peaks), len(reference_peaks), len(pairs)
    shape_rmse = None
    if len(pred_cycles) >= MIN_CYCLES:
        shape_rmse = float(np.sqrt(np.mean((np.mean(pred_cycles, axis=0) - np.mean(ref_cycles, axis=0)) ** 2)))
    metrics = dict(prediction_beats=n, reference_beats=m, matched_beats=tp,
                   unmatched_prediction=n - tp, unmatched_reference=m - tp,
                   precision=tp / n if n else None, recall=tp / m if m else None,
                   f1=2 * tp / (n + m) if n + m else None,
                   ibi_pairs=len(ibi), ibi_mae_ms=float(np.mean([row["absolute_error_ms"] for row in ibi])) if ibi else None,
                   shape_cycles=len(pred_cycles), mean_cycle_rmse=shape_rmse)
    return metrics, events, ibi, predicted_peaks, np.array(pred_cycles), np.array(ref_cycles)
