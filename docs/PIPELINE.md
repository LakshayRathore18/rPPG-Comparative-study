# Numbered pipeline

The spatial branches share decoding. Each spatial branch supplies the same eight temporal RGB traces to its two extractors. The stages retain the numeric settings in [config.py](../config.py).

| Stage | Implementation | Numerical detail |
| --- | --- | --- |
| 01 | [Video loading](../pipeline/stage_01_video_loading.py) | Sequential Windows Media Foundation decoding records native and frame-index clocks. Timeline validation bounds interval error and drift. |
| 02 | [Face detection](../pipeline/stage_02_face_detection.py) | The bundled Haar cascade detects one valid face box. A five-frame median smooths the crop, and a prior box may be held for at most five frames. |
| 03 | [SLIC](../pipeline/stage_03_superpixel_segmentation.py) | OpenCV SLIC targets approximately 150 regions. The region size scales with the image or crop dimensions. |
| 04 | [Features](../pipeline/stage_04_superpixel_features.py) | Each local region contributes an area and mean RGB from the input's original pixel grid. |
| 05 | [Colour grouping](../pipeline/stage_05_colour_grouping.py) | Fit up to eight chromaticity prototypes using area-weighted clustering on the first two seconds. The grouped prediction requires eight prototypes. |
| 06 | [Temporal RGB](../pipeline/stage_06_temporal_rgb.py) | Take an area- and membership-weighted RGB mean for each group and frame. The support policy requires at least 99% measured frame area and 0.5% effective area for a group. |
| 07a | [Modified POS](../pipeline/stage_07a_pos.py) | Mean-normalize sliding RGB windows and combine two individually bandpassed projections. |
| 07b | [CHROM](../pipeline/stage_07b_chrom.py) | Mean-normalize RGB windows and combine the filtered chrominance projections. |
| 08 | [Filtering](../pipeline/stage_08_filtering.py) | Apply a final zero-phase Butterworth bandpass within finite runs. Candidate preparation uses the filtered signal, counts, validity and edge distance. |
| 09 | [Group selection](../pipeline/stage_09_group_selection.py) | Rank eligible candidates with a video-only spectral and temporal coverage score. |
| 10 | [Waveform output](../pipeline/stage_10_waveform_output.py) | Write the selected candidate with decoder timestamps and a validity mask. |

## Chromaticity and weighted pooling

For region RGB vector `cᵢ` with positive intensity, use chromaticity `qᵢ = cᵢ / sum(cᵢ)`. Prototype initialization starts from the area-weighted mean, adds distinct farthest points, then refines with area-weighted assignments. For centre `μₖ` and bandwidth `σ = 0.025`, each soft membership is proportional to `exp(−||qᵢ − μₖ||² / (2σ²))` and normalized across groups. Group `k` receives pooled RGB `sum(aᵢ wᵢₖ cᵢ) / sum(aᵢ wᵢₖ)` for region areas `aᵢ`.

## Waveform extraction

Both extractors divide each colour channel by its window mean. Window length is `ceil(1.6 × fps)` rounded up to the next even integer. Invalid RGB breaks the timeline into finite runs.

- **Modified POS** forms `S₁ = Gₙ − Bₙ` and `S₂ = −2Rₙ + Gₙ + Bₙ`. A third-order zero-phase Butterworth filter at 0.7–3.5 Hz filters both projections within each window. Combine them as `S₁ + αS₂` where `α = std(S₁) / std(S₂)` on the filtered projections. Centre each accepted pulse and sum its overlapping contributions at stride one.
- **CHROM** forms `X = 3Rₙ − 2Gₙ` and `Y = 1.5Rₙ + Gₙ − 1.5Bₙ`. Apply the same projection bandpass and use `X − (std(X)/std(Y))Y` on the filtered projections. The extractor advances by half a window and sums Hann-weighted contributions.

The final filter is a second-order zero-phase 0.7–3.5 Hz Butterworth bandpass with 15-sample odd padding on each run of at least 45 samples. The candidate selector trims 15 samples from filtered edges and uses runs of at least four seconds. It ranks groups by spectral concentration times sample coverage, then by coverage and ascending group ID. The final candidate is standardized over its supported samples.

The direct baselines use the mean RGB of each valid face crop. They run the corresponding extractor and candidate preparation on that single signal. Contact PPG enters only at evaluation.

## Local checkpoints

`run.py --allow-compute` stores checkpoints under `work/processing/`, grouped by recipe, recording ID and video fingerprint. The recipe includes pipeline sources, the model and numerical package versions. Processing uses a recording lock and atomically writes cache files and receipts. Visualization reads checkpoints and writes under `work/figures/`. The local output may contain identifiable images or time-ordered signals.
