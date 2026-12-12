
"""Write and seal the selected waveform and video-only support metadata."""
from time import perf_counter

from pipeline.storage import csv_file, json_file, load, numerical, seal, verify
from pipeline.stage_09_group_selection import selection

PREDICTION = "stage_10_waveform"


def cache_prediction(output, fields, fps, time, upstream, *, save_candidates=False):
    folder = output / PREDICTION
    receipt = folder / "prediction_receipt.json"
    cache = folder / "waveform.npz"
    csv = folder / "reconstructed_waveform.csv"
    quality = folder / "candidate_quality.csv"
    plan = folder / "prediction_plan.json"
    files = [cache, csv, quality, plan]
    if receipt.exists():
        verify(receipt, upstream, [path.name for path in files])
        return load(cache)
    began = perf_counter()
    arrays, candidates = selection(fields, fps, time)
    # Selected standardized values are stored separately for direct waveform access.
    if not save_candidates:
        arrays.pop("candidate_standardized")
    numerical(cache, **arrays)
    csv_file(csv, [dict(time_seconds=t, method_a_value=float(x) if valid else None, valid=int(valid))
                   for t, x, valid in zip(time, arrays["standardized"], arrays["valid"], strict=True)])
    csv_file(quality, [dict(group=c.group, eligible=c.eligible, concentration=c.concentration,
                            coverage=c.coverage, score=c.score, peak_hz_longest_run=c.peak_hz) for c in candidates])
    json_file(plan, dict(primary_method="A", selected_group=int(arrays["selected_group"]), fps=fps,
                          reference_accessed=False, numerical_precision="float64",
                          min_candidate_run_seconds=4.0, candidate_ranking=["score", "coverage", "lower group ID"]))
    seal(receipt, upstream, files, perf_counter()-began)
    return arrays
