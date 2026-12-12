"""Resolve local inputs and verify generated waveform checkpoints."""

from functools import cache
from hashlib import sha256
from pathlib import Path
import re

import cv2
import numpy as np
import scipy

from pipeline.storage import digest, load, read_json, verify

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "A1": ("full_frame", "pos"),
    "A2": ("full_frame", "chrom"),
    "B1": ("face_roi", "pos"),
    "B2": ("face_roi", "chrom"),
}
EXTRACTION_STAGES = {"pos": "07a", "chrom": "07b"}
BASELINES = {"face_modified_pos": "pos", "face_chrom": "chrom"}


class Study:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        path = self.path("dataset/manifest.json")
        manifest = read_json(path) if path.is_file() else {"schema_version": 1, "recordings": []}
        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported dataset manifest schema")
        self.recordings = {}
        for row in manifest["recordings"]:
            name = row["recording"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.casefold() in {
                    key.casefold() for key in self.recordings}:
                raise ValueError(f"Invalid or duplicate recording ID: {name}")
            for key in ("video", "ground_truth"):
                self.path(row[key])
            self.recordings[name] = row

    def path(self, relative):
        if Path(relative).is_absolute():
            raise ValueError(f"Use a repository-relative path: {relative}")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Project path escapes the repository: {relative}")
        return path

    def video(self, name):
        return self.path(self.recordings[name]["video"])

    @cache
    def video_hash(self, name):
        return digest(self.video(name))

    @cache
    def recipe(self):
        sources = sorted((self.root / "pipeline").glob("*.py"))
        files = [*sources, self.path("config.py"), self.path("configs/haarcascade_frontalface_default.xml")]
        parts = [*(digest(file) for file in files), cv2.__version__, np.__version__, scipy.__version__]
        return sha256("|".join(parts).encode()).hexdigest()

    def processing(self, name):
        return self.path(f"work/processing/{self.recipe()}/{name}/{self.video_hash(name)}")

    def receipt(self, name, method):
        root = self.processing(name)
        if method in BASELINES:
            return root / "face_roi/direct_baselines" / BASELINES[method] / "checkpoint.json"
        spatial, algorithm = METHODS[method]
        return root / spatial / algorithm / "stage_10_waveform/prediction_receipt.json"

    def prediction(self, name, method):
        receipt = self.receipt(name, method)
        if not receipt.is_file():
            raise ValueError(f"Prediction pending for {name}/{method}. Run it with --allow-compute.")
        verify(receipt)
        upstream = read_json(receipt)["upstream"]
        if upstream["configuration"] != self.recipe() or upstream["reference_accessed"] is not False:
            raise ValueError(f"Unexpected lineage for {name}/{method}")
        data = load(receipt.with_name("waveform.npz"))
        return data["time_seconds"], data["standardized"]
