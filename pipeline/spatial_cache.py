"""Cache spatial stages independently, with resumable frame blocks."""

from contextlib import closing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import config as cfg
from pipeline.stage_01_video_loading import validate_clock, video_frames
from pipeline.stage_03_superpixel_segmentation import segment_frame
from pipeline.stage_04_superpixel_features import reduce_rgb
from pipeline.storage import digest, json_file, load, numerical, seal, verify

DECODE = "stage_01_decoded_frames"
SLIC = "stage_03_superpixels"
RGB = "stage_04_superpixel_features"
BLOCK = 24


def blocks(count):
    return [(first, min(first + BLOCK, count)) for first in range(0, count, BLOCK)]


def names(folder, first):
    chunk = folder / "blocks" / f"{first:06d}"
    return chunk.with_suffix(".npy"), chunk.with_suffix(".npz"), chunk.with_suffix(".json")


def resume(receipt, inputs, required):
    if not receipt.exists():
        return None
    return verify(receipt, inputs, required)


def raw_video(row, output, configuration, progress):
    folder = output / DECODE
    expected = row["video_metadata"]
    count = expected["header_frames"]
    path = Path(row["video"]["path"])
    inputs = dict(video_sha256=row["video"]["sha256"], configuration_sha256=configuration)
    parts = blocks(count)
    complete = folder / "checkpoint.json"
    metadata = folder / "video_metadata.json"
    timeline = folder / "timeline.npz"
    summaries, clocks = [], []
    pending = False
    filenames = [metadata.name, timeline.name]
    for first, last in parts:
        pixels, clock, receipt = names(folder, first)
        filenames.append(receipt.relative_to(folder).as_posix())
        dependency = inputs | dict(first=first, stop=last)
        if resume(receipt, dependency, [pixels.name, clock.name]) is None:
            pending = True
        else:
            clocks.append(load(clock)["clock"])
            summaries.append(receipt)
    if complete.exists():
        if pending:
            raise ValueError("Completed decode checkpoint has missing blocks")
        return verify(complete, inputs, filenames)

    began = perf_counter()
    if pending:
        # Sequential decoding is required by frozen MSMF. A prefix already cached is
        # discarded and its timestamps checked before resuming an incomplete decode.
        summaries, clocks = [], []
        with closing(video_frames(path)) as source:
            for first, last in parts:
                pixels, clock, receipt = names(folder, first)
                saved = receipt.exists()
                observed = []
                frames = None if saved else np.empty((last-first, expected["height"], expected["width"], 3),
                                                       dtype=np.uint8)
                block_began = perf_counter()
                for index in range(first, last):
                    frame, info = next(source)
                    if (info["index"], info["fps"], info["header_frames"]) != (index, expected["fps"], count):
                        raise ValueError("Decode metadata differs from verified intake")
                    observed.append((info["decoder_seconds"], info["nominal_seconds"]))
                    if frames is not None:
                        frames[index-first] = frame
                if last == count and next(source, None) is not None:
                    raise ValueError("Unexpected extra decoded frame")
                times = np.array(observed)
                if saved:
                    np.testing.assert_array_equal(times, load(clock)["clock"])
                else:
                    numerical(pixels, array=frames)
                    numerical(clock, clock=times)
                    seal(receipt, inputs | dict(first=first, stop=last), [pixels, clock], perf_counter()-block_began)
                summaries.append(receipt)
                clocks.append(times)
                progress(DECODE, last, count, began)
    clock = np.concatenate(clocks)
    validate_clock(clock, expected["fps"])
    current = path.stat()
    if (current.st_size, current.st_mtime_ns) != (row["video"]["bytes"], row["video"]["mtime_ns"]):
        raise ValueError("Input video changed after verification")
    numerical(timeline, frame_index=np.arange(count), clock=clock)
    json_file(metadata, expected | dict(decoded_frames=count, first_decoder_seconds=float(clock[0, 0]),
        last_decoder_seconds=float(clock[-1, 0]), decoder_timestamp_span_seconds=float(clock[-1, 0]-clock[0, 0]),
        video_sha256=row["video"]["sha256"], decoder_version=cv2.__version__, pixel_format="uint8 BGR",
        frame_storage="Lossless decoded BGR in block NPYs, native index and decoder clock in timeline.npz."))
    return seal(complete, inputs, [metadata, timeline, *summaries], perf_counter()-began)


def label_block(frames):
    labels, counts, sizes, areas = [], [], [], []
    for frame in frames:
        label, size = segment_frame(frame)
        area = np.bincount(label.ravel())
        labels.append(label)
        counts.append(len(area))
        areas.append(area)
        sizes.append(size)
    return dict(labels=np.stack(labels), region_count=np.array(counts), region_size=np.array(sizes),
                offsets=np.r_[0, np.cumsum(counts)], area=np.concatenate(areas),
                valid=np.ones(len(labels), dtype=bool))


def measure_block(frames, segmentation):
    offsets = segmentation["offsets"]
    rgb, errors = [], []
    for frame, labels, first, last in zip(frames, segmentation["labels"], offsets[:-1], offsets[1:], strict=True):
        area, values, error = reduce_rgb(frame, labels)
        np.testing.assert_array_equal(area, segmentation["area"][first:last])
        rgb.append(values)
        errors.append(error)
    combined = np.concatenate(rgb)
    return dict(mean_rgb=combined, conservation_error=np.asarray(errors),
                valid=np.isfinite(combined).all(axis=1))


def spatial_stage(output, stage, count, dependencies, progress, *, decode=None):
    folder = output / stage
    complete = folder / "checkpoint.json"
    began = perf_counter()
    receipts = []
    for first, last in blocks(count):
        _, target, receipt = names(folder, first)
        pixels, _, pixel_receipt = names(decode or output / DECODE, first)
        inputs = dict(decoded_block=digest(pixel_receipt), first=first, stop=last)
        if stage == RGB:
            _, labels, label_receipt = names(output / SLIC, first)
            inputs["segmentation_block"] = digest(label_receipt)
        inputs |= dependencies
        if resume(receipt, inputs, [target.name]) is None:
            if complete.exists():
                raise ValueError(f"Completed stage has a missing block at {receipt}")
            block_began = perf_counter()
            frames = np.load(pixels, mmap_mode="r", allow_pickle=False)
            payload = label_block(frames) if stage == SLIC else measure_block(frames, load(labels))
            numerical(target, **payload)
            seal(receipt, inputs, [target], perf_counter()-block_began)
        receipts.append(receipt)
        progress(stage, last, count, began)
    if complete.exists():
        return verify(complete, dependencies, [path.relative_to(folder).as_posix() for path in receipts])
    return seal(complete, dependencies, receipts, perf_counter()-began)


def superpixels(output, count):
    """Restore frame order using the contiguous region IDs implicit in label-map values."""
    frames = []
    for first, _ in blocks(count):
        _, label_path, _ = names(output / SLIC, first)
        _, rgb_path, _ = names(output / RGB, first)
        # Read only small region arrays here. The large label maps are unnecessary for replay.
        with np.load(label_path, allow_pickle=False) as data:
            offsets, area = data["offsets"], data["area"]
        with np.load(rgb_path, allow_pickle=False) as data:
            rgb = data["mean_rgb"]
        frames.extend((rgb[i:j], area[i:j]) for i, j in zip(offsets[:-1], offsets[1:], strict=True))
    if len(frames) != count:
        raise ValueError("Unexpected frame count in superpixel cache")
    return frames
