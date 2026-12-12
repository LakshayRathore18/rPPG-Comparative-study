"""Reference-free face detection and crop-local spatial checkpoints."""

from time import perf_counter

import cv2
import numpy as np

from pipeline.spatial_cache import blocks, names
from pipeline.storage import digest, load, numerical, seal, verify
from pipeline.stage_03_superpixel_segmentation import segment_frame
from pipeline.stage_04_superpixel_features import reduce_rgb


MEDIAN_FRAMES = 5
HOLD_FRAMES = 5
MISSING = np.full(4, -1, dtype=np.int32)


class CropPolicy:
    """Smooth uniquely detected boxes and bridge a bounded number of misses."""

    def __init__(self):
        self.history = []
        self.last = MISSING
        self.last_index = -1

    def observe(self, index, rectangles, shape):
        height, width = shape[:2]
        raw = MISSING
        reason = "no_detection" if len(rectangles) == 0 else "multiple_detections"
        if len(rectangles) == 1:
            x, y, w, h = map(int, rectangles[0])
            clipped = np.clip([x, y, x + w, y + h], 0, [width, height, width, height])
            if (clipped[2:] - clipped[:2] >= 2).all():
                raw, reason = clipped, "unique_detection"
            else:
                reason = "invalid_box"
        self.history = [(i, box) for i, box in self.history if i > index - MEDIAN_FRAMES]
        if reason == "unique_detection":
            if index - self.last_index > HOLD_FRAMES + 1:
                self.history.clear()
            self.history.append((index, raw))
            self.last = np.rint(np.median([box for _, box in self.history], axis=0)).astype(np.int32)
            self.last_index = index
            return raw, self.last, reason, "detected"
        if self.last_index >= 0 and index - self.last_index <= HOLD_FRAMES:
            return raw, self.last, reason, "held"
        return raw, MISSING, reason, "missing"


def detection_block(frames, first, clock, classifier, parameters, policy):
    detections, raw, crops, reasons, status, mean = [], [], [], [], [], []
    for index, frame in enumerate(frames, first):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = np.asarray(classifier.detectMultiScale(gray, **parameters), dtype=np.int32).reshape(-1, 4)
        detections.append(boxes)
        measured, crop, reason, state = policy.observe(index, boxes, frame.shape)
        raw.append(measured)
        crops.append(crop)
        reasons.append(reason)
        status.append(state)
        x, y, right, bottom = crop
        mean.append(frame[y:bottom, x:right].mean(axis=(0, 1), dtype=np.float64)[::-1]
                    if state != "missing" else [np.nan] * 3)
    crops = np.stack(crops)
    area = np.prod(crops[:, 2:] - crops[:, :2], axis=1)
    counts = np.array([len(boxes) for boxes in detections])
    return dict(frame_index=np.arange(first, first + len(frames)), clock=clock,
                raw_xywh=np.concatenate(detections), detection_offsets=np.r_[0, counts.cumsum()],
                detection_count=counts, raw_xyxy=np.stack(raw), crop_xyxy=crops, reason=np.array(reasons),
                status=np.array(status), detected=np.array(status) == "detected", roi_valid=np.array(status) != "missing",
                roi_area_px=area, roi_frame_fraction=area / (frames.shape[1] * frames.shape[2]), face_rgb=np.stack(mean),
                history_index=np.array([i for i, _ in policy.history], dtype=int),
                history_box=np.asarray([box for _, box in policy.history], dtype=np.int32).reshape(-1, 4),
                last_index=np.array(policy.last_index), last_box=policy.last)


def segmentation_block(frames, crops):
    labels, areas, means, errors, sizes = [], [], [], [], []
    for frame, (x, y, right, bottom) in zip(frames, crops, strict=True):
        if x < 0:
            label, size = np.empty((0, 0), dtype=np.int32), 0
            area, mean, error = np.empty(0, dtype=int), np.empty((0, 3)), np.nan
        else:
            roi = frame[y:bottom, x:right]
            label, size = segment_frame(roi)
            area, mean, error = reduce_rgb(roi, label)
        labels.append(label)
        areas.append(area)
        means.append(mean)
        errors.append(error)
        sizes.append(size)
    return dict(labels=np.concatenate([label.ravel() for label in labels]),
                label_offsets=np.r_[0, np.cumsum([label.size for label in labels])],
                label_shapes=np.array([label.shape for label in labels]),
                region_offsets=np.r_[0, np.cumsum([len(area) for area in areas])],
                region_size=np.array(sizes), area=np.concatenate(areas), mean_rgb=np.concatenate(means),
                conservation_error=np.asarray(errors))


def process_blocks(folder, decode, decoded_hash, clock, configuration, classifier, parameters, progress):
    lineage = dict(decode=decoded_hash, configuration=configuration)
    detection = folder / "stage_02_face_detection"
    segmentation = folder / "stage_03_superpixels"
    policy = CropPolicy()
    face_receipts, slic_receipts = [], []
    began = perf_counter()
    for first, last in blocks(len(clock)):
        pixels, _, pixel_receipt = names(decode, first)
        _, face_path, face_receipt = names(detection, first)
        _, slic_path, slic_receipt = names(segmentation, first)
        dependencies = lineage | dict(decoded_block=digest(pixel_receipt), first=first, stop=last)
        face_inputs = dependencies | dict(previous_face=digest(face_receipts[-1]) if face_receipts else None)
        if face_receipt.exists():
            verify(face_receipt, face_inputs, [face_path.name])
            face = load(face_path)
            policy.history = list(zip(face["history_index"], face["history_box"], strict=True))
            policy.last_index, policy.last = int(face["last_index"]), face["last_box"]
        else:
            if (detection / "checkpoint.json").exists():
                raise ValueError(f"Completed face stage has a missing block at {face_receipt}")
            start = perf_counter()
            frames = np.load(pixels, mmap_mode="r", allow_pickle=False)
            face = detection_block(frames, first, clock[first:last], classifier, parameters, policy)
            del frames
            numerical(face_path, **face)
            seal(face_receipt, face_inputs, [face_path], perf_counter() - start)
        slic_inputs = dependencies | dict(face_block=digest(face_receipt))
        if slic_receipt.exists():
            verify(slic_receipt, slic_inputs, [slic_path.name])
        else:
            if (segmentation / "checkpoint.json").exists():
                raise ValueError(f"Completed crop SLIC stage has a missing block at {slic_receipt}")
            start = perf_counter()
            frames = np.load(pixels, mmap_mode="r", allow_pickle=False)
            payload = segmentation_block(frames, face["crop_xyxy"])
            del frames
            numerical(slic_path, **payload)
            seal(slic_receipt, slic_inputs, [slic_path], perf_counter() - start)
        face_receipts.append(face_receipt)
        slic_receipts.append(slic_receipt)
        progress("face_detection_and_crop_slic", last, len(clock), began)
    seals = {}
    for stage, receipts in ((detection, face_receipts), (segmentation, slic_receipts)):
        checkpoint = stage / "checkpoint.json"
        parents = lineage | seals
        required = [p.relative_to(stage).as_posix() for p in receipts]
        seals[stage.name] = (verify(checkpoint, parents, required) if checkpoint.exists() else
                             seal(checkpoint, parents, receipts, perf_counter() - began))
    return seals


def restore_blocks(folder, count):
    frames, face_parts, region_counts, region_sizes = [], [], [], []
    for first, _ in blocks(count):
        _, face_path, _ = names(folder / "stage_02_face_detection", first)
        _, slic_path, _ = names(folder / "stage_03_superpixels", first)
        face_parts.append(load(face_path))
        with np.load(slic_path, allow_pickle=False) as data:
            offsets, area, rgb = (data[key] for key in ("region_offsets", "area", "mean_rgb"))
            region_counts.append(np.diff(offsets))
            region_sizes.append(data["region_size"])
        frames.extend((rgb[a:b], area[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=True))
    keys = ("frame_index", "clock", "raw_xyxy", "crop_xyxy", "detection_count", "reason", "status", "detected",
            "roi_valid", "roi_area_px", "roi_frame_fraction", "face_rgb")
    face = {key: np.concatenate([part[key] for part in face_parts]) for key in keys}
    face.update(region_count=np.concatenate(region_counts), region_size=np.concatenate(region_sizes))
    np.testing.assert_array_equal(face["frame_index"], np.arange(count))
    np.testing.assert_array_equal(face["roi_area_px"], [area.sum() for _, area in frames])
    return frames, face
