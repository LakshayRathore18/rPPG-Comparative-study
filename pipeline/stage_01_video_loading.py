"""Sequential Windows Media Foundation decoding on the native video clock."""
from pathlib import Path

import cv2
import numpy as np

import config as cfg


def video_frames(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Video file does not exist: {path}")
    cv2.setNumThreads(cfg.OPENCV_THREADS)
    capture = cv2.VideoCapture(str(path.resolve()), cv2.CAP_MSMF)
    try:
        if not capture.isOpened() or capture.getBackendName() != cfg.DECODER:
            raise ValueError("Could not open the video with Windows Media Foundation (MSMF)")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        header_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 2 * cfg.BAND_HZ[1] or header_count < 1:
            raise ValueError("Video must report a positive frame count and FPS above the filter Nyquist limit")
        previous = -1.
        shape = None
        for index in range(header_count):
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise ValueError(f"Decode failed at frame {index} of {header_count}")
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Expected uint8 BGR at frame {index}")
            if shape is None:
                shape = frame.shape
            if frame.shape != shape:
                raise ValueError(f"Frame shape changed at frame {index}")
            timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.
            if not np.isfinite(timestamp) or timestamp < 0 or timestamp <= previous:
                raise ValueError(f"Invalid raw decoder timestamp at frame {index}: {timestamp}")
            yield frame, dict(index=index, decoder_seconds=timestamp, nominal_seconds=index / fps,
                              fps=fps, header_frames=header_count, decoder=cfg.DECODER)
            previous = timestamp
        if capture.read()[0]:
            raise ValueError("Decoder returned frames beyond the reported count")
    finally:
        capture.release()


def validate_clock(clock, fps):
    if not np.isfinite(fps) or fps <= 2 * cfg.BAND_HZ[1]:
        raise ValueError("FPS must be finite and above the filter Nyquist limit")
    if clock.ndim != 2 or clock.shape[1] != 2 or len(clock) < 2 or not np.isfinite(clock).all():
        raise ValueError("At least two finite decoder and nominal timestamps are required")
    nominal = np.arange(len(clock)) / fps
    if not np.allclose(clock[:, 1], nominal, rtol=0, atol=1e-9):
        raise ValueError("Nominal timestamps disagree with native FPS and frame indices")
    for label, times in zip(("decoder", "nominal"), clock.T, strict=True):
        step = np.diff(times)
        if (times[0] < 0 or (step <= 0).any() or
                np.max(np.abs(step * fps - 1)) > cfg.MAX_PERIOD_ERROR or
                np.max(np.abs(times - nominal)) * fps > cfg.MAX_DRIFT_FRAMES):
            raise ValueError(f"Irregular {label} timestamps on the native timeline")
