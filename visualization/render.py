
"""Render numbered stage figures from local checkpoints."""
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import numpy as np

from pipeline.cache import EXTRACTION_STAGES, METHODS
from pipeline.spatial_cache import blocks, names
from visualization.rgb_visualization import rgb_figure
from visualization.spatial_visualization import render_frame, representative_indices
from visualization.waveform_visualization import (
    candidates_figure, selection_figure, waveform_figure,
)

STAGE_OUTPUT = {
    "01":"stage_01_decoded_frames","02":"stage_02_face_detection","03":"stage_03_superpixels",
    "04":"stage_04_mean_colours","05":"stage_05_colour_groups","06":"stage_06_temporal_rgb",
    "07a":"stage_07a_candidates","07b":"stage_07b_candidates","08":"stage_08_filtering",
    "09":"stage_09_selection","10":"stage_10_waveform",
}


def _stage(output, number):
    return output/STAGE_OUTPUT[number]


def _materialize_spatial(out, paths, arrays, verify, name, spatial, count, frames, valid=None):
    if "01" not in paths:
        return {}
    chosen = frames if frames is not None else representative_indices(count, valid)
    _arrays = lru_cache(maxsize=4)(arrays)
    rendered = {}
    for index in chosen:
        if not 0 <= index < count:
            raise ValueError(f"{name}: frame {index} is outside 0..{count-1}")
        rendered[str(index)] = render_frame(out, paths, _arrays, verify, name, spatial, index)
    return rendered


def _temporal(out, name, spatial, time, rgb):
    rgb_figure(_stage(out,"06")/"channels.png", f"{name}  |  {spatial.replace('_',' ')}  |  24 RGB traces", time, rgb)


def _method_figures(out, name, method, time, wave, candidates, raw, filtered, score):
    title = f"{name}  |  {method}"
    if candidates is not None:
        stage = EXTRACTION_STAGES[METHODS[method][1]]
        candidates_figure(_stage(out,stage)/"all_candidates.png", title+"  |  Eight candidate waveforms", time, candidates)
    if raw is not None and filtered is not None:
        candidates_figure(_stage(out,"08")/"before_after.png", title+"  |  Final filter", time, raw, filtered)
    if score is not None:
        selection_figure(_stage(out,"09")/"scores.png",title,*score)
    waveform_figure(_stage(out,"10")/"selected_waveform.png",title,time,wave)




def render_recording(study, name, methods, frames):
    from pipeline.execution import STAGES
    from pipeline.spatial_cache import DECODE, RGB, SLIC
    from pipeline.storage import load, verify
    from pipeline.temporal_cache import GROUPING, TEMPORAL

    folder = study.processing(name)
    output = study.path(f"work/figures/{name}")
    decode = folder / DECODE
    verify(decode / "checkpoint.json")
    spatial_rendered = set()
    for method in methods:
        time, wave = study.prediction(name, method)
        spatial, algorithm = METHODS[method]
        spatial_root = folder / spatial
        if spatial not in spatial_rendered:
            grouping = spatial_root / GROUPING
            paths = {"01": decode, "03": spatial_root / SLIC, "05": grouping}
            if spatial == "face_roi":
                paths["02"] = spatial_root / "stage_02_face_detection"
                valid = np.concatenate([load(names(paths["02"], first)[1])["roi_valid"]
                                        for first, _ in blocks(len(time))])
                temporal = grouping
            else:
                paths["04"] = spatial_root / RGB
                valid = None
                temporal = spatial_root / TEMPORAL
            for path in {*paths.values(), temporal}:
                receipt = path / "checkpoint.json"
                if receipt.is_file():
                    verify(receipt)
            shared = output / spatial / "shared"
            _materialize_spatial(shared, paths, load, lambda path: path, name, spatial, len(time), frames, valid)
            _temporal(shared, name, spatial, time, load(temporal / "temporal_rgb.npz")["rgb"])
            spatial_rendered.add(spatial)
        extraction = spatial_root / algorithm / STAGES[algorithm]
        verify(extraction / "checkpoint.json")
        fields = load(extraction / "candidates.npz")
        result = load(study.receipt(name, method).with_name("waveform.npz"))
        score = result["scores"], result["eligible"], int(result["selected_group"])
        _method_figures(output / spatial / algorithm, name, method, time, wave,
                        fields["overlap_added"], fields["overlap_added"], fields["filtered"], score)
    print(f"{name}: figures saved to {output}")
