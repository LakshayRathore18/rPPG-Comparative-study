"""Run the four methods with resumable checkpoints."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import config as cfg
from pipeline.cache import METHODS, Study
from pipeline.face_grouping import group_roi
from pipeline.spatial_cache import DECODE, RGB, SLIC, blocks, names, raw_video, spatial_stage, superpixels
from pipeline.stage_02_face_detection import process_blocks, restore_blocks
from pipeline.stage_07a_pos import extract_pos
from pipeline.stage_07b_chrom import candidate_fields, extract, parameters
from pipeline.stage_09_group_selection import pulse_fields
from pipeline.stage_10_waveform_output import PREDICTION, cache_prediction
from pipeline.storage import digest, load, numerical, read_json, seal, verify
from pipeline.temporal_cache import GROUPING, TEMPORAL, cache_grouping, cache_temporal

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS")
CASCADE = "configs/haarcascade_frontalface_default.xml"
DETECTOR = dict(scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
STAGES = {"pos": "stage_07a_extraction", "chrom": "stage_07b_extraction"}


def _decode(study, name, folder, version, progress):
    path = study.video(name)
    before = path.stat()
    source = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
    try:
        if not source.isOpened() or source.getBackendName() != cfg.DECODER:
            raise ValueError(f"Windows Media Foundation (MSMF) could not open {name}")
        metadata = dict(
            width=int(source.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(source.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            header_frames=int(source.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(source.get(cv2.CAP_PROP_FPS)),
            decoder=cfg.DECODER,
        )
        if min(metadata["width"], metadata["height"], metadata["header_frames"]) < 1 or (
                not np.isfinite(metadata["fps"]) or metadata["fps"] <= 2 * cfg.BAND_HZ[1]):
            raise ValueError(f"Invalid video geometry or FPS for {name}")
    finally:
        source.release()
    row = dict(video=dict(path=str(path), sha256=study.video_hash(name), bytes=before.st_size,
                          mtime_ns=before.st_mtime_ns), video_metadata=metadata)
    return folder / DECODE, raw_video(row, folder, version, progress)


def candidate(rgb, fps, algorithm):
    if algorithm == "pos":
        pulse = extract_pos(rgb, fps)
        fields = {key: getattr(pulse, key) for key in ("filtered", "count", "status", "edge")}
        return fields | {"overlap_added": pulse.overlap_added}
    traces = extract(rgb, fps)
    return candidate_fields(traces, parameters(fps)[0]) | {"overlap_added": traces["admission_overlap_added"]}


def _extract(folder, rgb, fps, algorithm, lineage):
    checkpoint = folder / "checkpoint.json"
    payload = folder / "candidates.npz"
    if checkpoint.is_file():
        verify(checkpoint, lineage, [payload.name])
        arrays = load(payload)
        fields = [{key: values[:, group] for key, values in arrays.items()} for group in range(rgb.shape[1])]
    else:
        started = perf_counter()
        fields = [candidate(signal, fps, algorithm) for signal in rgb.transpose(1, 0, 2)]
        numerical(payload, **{key: np.column_stack([group[key] for group in fields]) for key in fields[0]})
        seal(checkpoint, lineage, [payload], perf_counter() - started)
    return fields, digest(checkpoint)


def _direct_face(study, folder, algorithms):
    face = folder / "face_roi/stage_02_face_detection"
    face_receipt = verify(face / "checkpoint.json")
    metadata = read_json(folder / DECODE / "video_metadata.json")
    fps = metadata["fps"]
    time = load(folder / DECODE / "timeline.npz")["clock"][:, 0]
    time = time - time[0]
    signals = []
    for first, _ in blocks(metadata["header_frames"]):
        _, payload, receipt = names(face, first)
        verify(receipt, required=[payload.name])
        signals.append(load(payload)["face_rgb"])
    face_rgb = np.concatenate(signals)
    for algorithm in sorted(algorithms):
        target = folder / "face_roi/direct_baselines" / algorithm
        receipt = target / "checkpoint.json"
        payload = target / "waveform.npz"
        lineage = dict(configuration=study.recipe(), face=face_receipt, algorithm=algorithm,
                       reference_accessed=False)
        if receipt.is_file():
            verify(receipt, lineage, [payload.name])
            continue
        started = perf_counter()
        waveform = pulse_fields(0, candidate(face_rgb, fps, algorithm), fps).normalized
        numerical(payload, time_seconds=time, standardized=waveform)
        seal(receipt, lineage, [payload], perf_counter() - started)


def process(root, name, methods, cv_threads):
    study = Study(Path(root))
    cv2.setNumThreads(cv_threads)
    cfg.OPENCV_THREADS = cv_threads

    def progress(stage, current, total, started):
        if current == total:
            print(f"{name} {stage} {total}/{total} ({perf_counter() - started:.1f}s)", flush=True)

    with recording_lock(study.path(f"work/locks/{name}")):
        version = study.recipe()
        folder = study.processing(name)
        spatial_inputs = {}
        for method in methods:
            spatial, algorithm = METHODS[method]
            base = folder / spatial / algorithm
            if (base / PREDICTION / "prediction_receipt.json").is_file():
                study.prediction(name, method)
                continue
            if spatial not in spatial_inputs:
                spatial_inputs[spatial] = _rgb(study, name, folder, spatial, version, progress)
            time, rgb, temporal = spatial_inputs[spatial]
            fps = read_json(folder / DECODE / "video_metadata.json")["fps"]
            lineage = dict(configuration=version, temporal=temporal, spatial=spatial, algorithm=algorithm)
            fields, extraction = _extract(base / STAGES[algorithm], rgb, fps, algorithm, lineage)
            cache_prediction(base, fields, fps, time, lineage | dict(extraction=extraction, reference_accessed=False))
        face_methods = {METHODS[method][1] for method in methods if METHODS[method][0] == "face_roi"}
        if face_methods:
            _direct_face(study, folder, face_methods)
    return name


@contextmanager
def recording_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".recording.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Another process is writing {folder.name}") from error
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Closing the file releases either OS lock, including after failure.
        yield


def _rgb(study, name, root, spatial, version, progress):
    base = root/spatial
    decode, decoded_hash = _decode(study,name,root,version,progress)
    clock = load(decode/"timeline.npz")["clock"]
    time = clock[:, 0] - clock[0, 0]
    count = len(clock)
    lineage = dict(decode=decoded_hash, configuration=version)
    if spatial == "full_frame":
        slic = spatial_stage(base, SLIC, count, lineage, progress, decode=decode)
        rgb_features = spatial_stage(base, RGB, count, lineage | dict(slic=slic), progress, decode=decode)
        frames = superpixels(base, count)
        metadata = read_json(decode/"video_metadata.json")
        area = metadata["width"] * metadata["height"]
        group = cache_grouping(base, frames, clock, area, lineage | dict(features=rgb_features))
        group_hash = digest(base/GROUPING/"checkpoint.json")
        temporal = cache_temporal(base, group, area, lineage | dict(grouping=group_hash))
        checkpoint = base/TEMPORAL/"checkpoint.json"
    else:
        classifier = cv2.CascadeClassifier(str(study.path(CASCADE)))
        if classifier.empty():
            raise ValueError("Cannot load the frozen Haar cascade")
        seals = process_blocks(base, decode, decoded_hash, clock, version, classifier, DETECTOR, progress)
        pair = base/GROUPING
        checkpoint = pair/"checkpoint.json"
        outputs = [pair/"grouping.npz", pair/"temporal_rgb.npz"]
        parents = lineage | seals
        if checkpoint.is_file():
            verify(checkpoint, parents, [p.name for p in outputs])
            temporal = load(outputs[1])
        else:
            started = perf_counter()
            frames, face = restore_blocks(base, count)
            np.testing.assert_array_equal(clock, face["clock"])
            grouping, temporal = group_roi(frames, clock, face["roi_area_px"])
            numerical(outputs[0], **grouping)
            numerical(outputs[1], **temporal)
            seal(checkpoint, parents, outputs, perf_counter()-started)
    if temporal["rgb"].shape != (len(clock), 8, 3):
        raise ValueError(f"Missing eight-group RGB cache for {name}/{spatial}")
    return time, temporal["rgb"], digest(checkpoint)


def run_processing(study, names, methods, workers, cv_threads, blas_threads):
    for variable in THREAD_ENV:
        os.environ[variable] = str(blas_threads)
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        pending = [pool.submit(process,str(study.root),name,methods,cv_threads) for name in names]
        return [job.result() for job in pending]
