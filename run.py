"""Run, score, or visualize the comparative rPPG pipeline."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    defaults = json.loads((ROOT / "configs/execution.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--recording")
    selection.add_argument("--recordings", nargs="+")
    selection.add_argument("--all", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list-recordings", action="store_true")
    actions.add_argument("--dry-run", action="store_true", help="List the selected recordings and methods")
    actions.add_argument("--allow-compute", action="store_true", help="Compute missing checkpoints")
    actions.add_argument("--evaluate-only", action="store_true", help="Score completed predictions")
    actions.add_argument("--visualize-only", action="store_true", help="Render completed checkpoints locally")
    actions.add_argument("--cache-only", action="store_true", help="Verify completed predictions")
    actions.add_argument("--plot-results", action="store_true", help="Regenerate charts from published aggregate metrics")
    parser.add_argument("--roi", choices=("full_frame", "face_roi", "both"), default="both")
    parser.add_argument("--method", choices=("pos", "chrom", "both"), default="both", help="pos selects modified POS")
    parser.add_argument("--resume", action="store_true", help="Use verified checkpoints, also the compute default")
    parser.add_argument("--frame", type=int, action="append", help="Spatial frame index for --visualize-only")
    parser.add_argument("--workers", type=int, default=defaults["recording_workers"])
    parser.add_argument("--opencv-threads", type=int, default=defaults["opencv_threads_per_worker"])
    parser.add_argument("--blas-threads", type=int, default=defaults["blas_threads_per_worker"])
    args = parser.parse_args()
    if min(args.workers, args.opencv_threads, args.blas_threads) < 1:
        parser.error("Worker and thread counts must be positive")
    if args.frame and not args.visualize_only:
        parser.error("--frame requires --visualize-only")
    if args.resume and not args.allow_compute:
        parser.error("--resume requires --allow-compute")
    if args.allow_compute and not (args.recording or args.recordings or args.all):
        parser.error("--allow-compute requires an explicit recording selection or --all")

    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(args.blas_threads)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
    if args.plot_results:
        from visualization.comparison_visualization import render_aggregate
        render_aggregate(ROOT / "results/aggregate_metrics.csv", ROOT / "work/publication_charts")
        return 0

    from pipeline.cache import METHODS, Study

    try:
        study = Study()
        names = tuple(dict.fromkeys(args.recordings or ([args.recording] if args.recording else study.recordings)))
        unknown = set(names) - study.recordings.keys()
        if unknown:
            parser.error(f"Unknown recordings: {', '.join(sorted(unknown))}")
        if args.list_recordings:
            print("\n".join(names) if names else "No recordings configured. See dataset/README.md.")
            return 0
        if not names:
            parser.error("No recordings configured. See dataset/README.md.")
        methods = tuple(method for method, (roi, algorithm) in METHODS.items()
                        if args.roi in ("both", roi) and args.method in ("both", algorithm))
        if args.dry_run:
            for name in names:
                print(name, *methods)
        elif args.allow_compute:
            from pipeline.execution import run_processing
            run_processing(study, names, methods, args.workers, args.opencv_threads, args.blas_threads)
        elif args.evaluate_only:
            from evaluation.comparison import run_evaluation
            run_evaluation(study, names, methods)
        elif args.visualize_only:
            from visualization.render import render_recording
            for name in names:
                render_recording(study, name, methods, args.frame)
        else:
            for name in names:
                for method in methods:
                    time, _ = study.prediction(name, method)
                    print(f"{name} {method}: verified {len(time)} decoder samples")
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
