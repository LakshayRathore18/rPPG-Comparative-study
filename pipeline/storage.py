"""Atomic, content-addressed cache checkpoints for the frozen waveform batch."""

import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import sleep
import uuid
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npformat


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic(path, write, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open(mode, **({"encoding": "utf-8", "newline": ""} if mode == "w" else {})) as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                # Windows readers briefly hold files without delete sharing.
                sleep(.02 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def json_file(path, values):
    atomic(path, lambda stream: json.dump(values, stream, indent=2, allow_nan=False), "w")


def csv_file(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic(path, write, "w")


def numerical(path, **arrays):
    if path.suffix == ".npy":
        atomic(path, lambda stream: np.save(stream, arrays["array"], allow_pickle=False))
    else:
        atomic(path, lambda stream: np.savez_compressed(stream, **arrays))


def array_header(stream):
    version = npformat.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = npformat.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = npformat.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY version {version}")
    if dtype.hasobject:
        raise ValueError("Cache contains an object array")
    return dict(shape=list(shape), dtype=dtype.str, fortran_order=fortran)


def array_headers(path):
    if path.suffix == ".npy":
        with path.open("rb") as stream:
            return {"array": array_header(stream)}
    if path.suffix == ".npz":
        headers = {}
        with ZipFile(path) as archive:
            for name in archive.namelist():
                with archive.open(name) as stream:
                    headers[Path(name).stem] = array_header(stream)
        return headers
    return {}


def inventory(base, paths):
    return {path.relative_to(base).as_posix(): dict(
        bytes=path.stat().st_size, sha256=digest(path), arrays=array_headers(path)) for path in paths}


def seal(receipt, inputs, paths, seconds):
    json_file(receipt, dict(schema_version=1, state="complete", upstream=inputs,
                            seconds=seconds, files=inventory(receipt.parent, paths)))
    return digest(receipt)


def verify(receipt, inputs=None, required=None, *, members=None):
    record = read_json(receipt)
    if (record["schema_version"] != 1 or record["state"] != "complete"
            or (inputs is not None and record["upstream"] != inputs)):
        raise ValueError(f"Stale or incomplete checkpoint {receipt}")
    if required is not None and set(record["files"]) != set(required):
        raise ValueError(f"Unexpected checkpoint files in {receipt}")
    files = record["files"]
    for name in files if members is None else members:
        expected = files[name]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe checkpoint path {name}")
        path = receipt.parent / relative
        if (path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]
                or array_headers(path) != expected["arrays"]):
            raise ValueError(f"Cache integrity failure at {path}")
    return digest(receipt)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def results_snapshot(root, excluded):
    return {path.relative_to(root).as_posix(): [path.stat().st_size, digest(path)]
            for folder in sorted(root.iterdir()) if folder.name not in excluded
            for path in ([folder] if folder.is_file() else sorted(folder.rglob("*")))
            if path.is_file()}
