"""Score generated waveform checkpoints on recording-wise common support."""

import numpy as np

from evaluation.alignment import FITTED, NOMINAL, Evaluation, lag_grid
from evaluation.common_support import common_support
from evaluation.contact_ppg import parse_reference, prepare_reference
from pipeline.cache import BASELINES, METHODS
from pipeline.spatial_cache import DECODE
from pipeline.storage import csv_file, read_json
from visualization.waveform_visualization import comparisons


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["support"], row["alignment"], row["method"]), []).append(row)
    for (support, alignment, method), group in groups.items():
        result = dict(support=support, alignment=alignment, method=method, recordings=len(group))
        for metric in ("standardized_mae", "standardized_mse", "standardized_rmse", "pearson_r",
                       "f1", "ibi_mae_ms", "coverage", "native_prediction_coverage"):
            values = [row[metric] for row in group if row[metric] is not None]
            result[metric] = float(np.mean(values)) if values else None
            result[f"{metric}_n"] = len(values)
        yield result


def run_evaluation(study, names, methods):
    output = study.path("work/evaluation")
    rows = []
    direct = tuple(method for method, algorithm in BASELINES.items()
                   if any(METHODS[group] == ("face_roi", algorithm) for group in methods))
    for name in names:
        data = {method: study.prediction(name, method) for method in (*methods, *direct)}
        time = data[methods[0]][0]
        for clock, _ in data.values():
            np.testing.assert_array_equal(clock, time)
        fps = read_json(study.processing(name) / DECODE / "video_metadata.json")["fps"]
        source = study.path(study.recordings[name]["ground_truth"])
        clock, samples, fs, _ = parse_reference(source.read_text(encoding="utf-8-sig"))
        segments, _, _ = prepare_reference(clock, samples, fs, fps)
        evaluator = Evaluation(time, fps, lag_grid(time, segments, fps))
        supports = {"grouped_common": methods}
        if direct:
            supports["with_baselines_common"] = (*methods, *direct)
        for label, included in supports.items():
            mask = common_support((data[method][1] for method in included), len(time))
            panels = {mode: [] for mode in (NOMINAL, FITTED)}
            for method in included:
                wave = data[method][1]
                detail = {}
                scores = evaluator.score(wave, mask, details=detail)
                native = float(evaluator.exposure[np.isfinite(wave)].sum() / evaluator.exposure.sum())
                for mode in panels:
                    rows.append(dict(recording=name, support=label, alignment=mode, method=method) |
                                scores[mode] | dict(native_prediction_coverage=native))
                    panels[mode].append((method, mode, detail[f"{mode}__standardized_pair"]))
            for mode, series in panels.items():
                comparisons(output / name / f"{label}_{mode}.png", f"{name} | {label}", time, series)
        print(f"{name}: evaluated {', '.join(data)}")
    csv_file(output / "recording_metrics.csv", rows)
    csv_file(output / "aggregate_metrics.csv", list(aggregate(rows)))
