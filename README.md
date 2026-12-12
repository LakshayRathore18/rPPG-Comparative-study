# Remote Photoplethysmography Using Superpixel Colour Grouping

**A comparative waveform reconstruction study · BTech research project**

Remote photoplethysmography (rPPG) estimates the pulse waveform from small colour changes in video. We study **waveform reconstruction** against a contact PPG reference. The primary outcomes describe waveform agreement, with beat and interbeat-interval measures as supporting diagnostics.

SLIC superpixels replace individual pixels with local regions. Pooling those regions by colour yields eight RGB traces per spatial branch. We evaluate whether grouping these traces changes agreement relative to direct facial RGB extraction and whether face cropping or the choice of waveform extractor changes the result.

| Method | Spatial input | Signal extraction |
| --- | --- | --- |
| A1 | Full frame → SLIC → colour grouping | Modified POS |
| A2 | Full frame → SLIC → colour grouping | CHROM |
| B1 | Face ROI → SLIC → colour grouping | Modified POS |
| B2 | Face ROI → SLIC → colour grouping | CHROM |
| Direct modified POS | Mean RGB of each valid face crop | Modified POS |
| Direct CHROM | Mean RGB of each valid face crop | CHROM |

## Research objectives

- Compare full-frame processing with a detected face region of interest (ROI).
- Evaluate SLIC-based soft colour grouping as a way to build spatially distinct RGB traces.
- Compare modified POS and CHROM on the same grouped signals within each spatial branch.
- Compare grouped face-ROI extraction with direct mean facial RGB for each extractor.

## Architecture

```mermaid
flowchart LR
    V["01 Load video"] --> SF["03 Full-frame SLIC"]
    V --> F["02 Detect face ROI"] --> SR["03 Face ROI SLIC"]
    SF --> GF["04–06 Region features, groups and RGB"]
    SR --> GR["04–06 Region features, groups and RGB"]
    GF --> A1["07a A1 · Modified POS"]
    GF --> A2["07b A2 · CHROM"]
    GR --> B1["07a B1 · Modified POS"]
    GR --> B2["07b B2 · CHROM"]
    A1 & A2 & B1 & B2 --> S["08–09 Filter and select per method"]
    S --> W["10 Reconstructed waveforms"]
    F -.-> D["Direct baselines · Mean facial RGB"]
    D --> E["Waveform evaluation"]
    W --> E
    P["Contact PPG"] --> E
```

## Numbered pipeline and representative example

**R09 is a selected best-performing illustration.** It had the lowest B2 nominal standardized MAE among the ten recordings (0.636). Stages 01–05 show the decoded midpoint frame and its saved processing outputs. The frame appears with participant permission. Stages 06–08 and 10 show the same three-second excerpt of derived camera signals. Stage 09 summarizes the full recording.

### 01 · Video loading

Decode BGR frames and retain their native timestamps. The timestamp grid anchors all temporal processing and comparison.

![The actual midpoint video frame decoded from R09.](results/figures/01_video_input.png)

*The decoded R09 frame at index 1009, before face detection or segmentation.*

### 02 · Optional face detection

Detect a single face and stabilize its crop across frames. The ROI limits the contribution of background pixels.

![Face detection box and stabilized ROI over the original frame, alongside the resulting face crop.](results/figures/02_face_roi.png)

*The detector box and stabilized ROI are overlaid on the original frame at left. The crop at right is the input to the face-ROI branch.*

### 03 · SLIC superpixel segmentation

Partition the image or crop into compact colour-similar regions so downstream pooling can operate on local spatial units.

![Actual SLIC overlays on the full video frame and on the independently segmented face crop.](results/figures/03_slic.png)

*The full-frame branch produced 139 superpixels. SLIC ran independently on the face crop and produced 150 superpixels.*

### 04 · Superpixel feature extraction

Measure area and mean RGB for each region. These features supply chromaticity and area weights to grouping.

![Full frame and face ROI with each superpixel filled by its cached mean RGB.](results/figures/04_mean_colours.png)

*Each region is filled with its own mean RGB to show the colour features used for grouping.*

![Cached face-ROI region features in red and green chromaticity. Larger markers represent larger regions.](results/figures/04_features.png)

*Cached face-ROI region features in red and green chromaticity. Larger markers represent larger regions.*

### 05 · Colour grouping

Learn eight prototypes from calibration frames and assign soft, area-weighted memberships. Fixed prototypes give each group a consistent description over time.

![Spatial map of dominant face-ROI colour groups and the effective area contributed to all eight groups.](results/figures/05_groups.png)

*The map colours each displayed superpixel by its highest-membership group. The bars use all soft memberships to show how much of the ROI contributes to each group.*

### 06 · Temporal RGB signal extraction

Pool regional RGB into eight timestamped triplets. These traces turn small colour variations across frames into inputs for pulse extraction.

![Percent change from the excerpt mean for the red, green and blue channels of each face-ROI group.](results/figures/06_temporal_rgb.png)

*Percent change from the excerpt mean for the red, green and blue channels of each face-ROI group.*

### 07 · Waveform extraction

Project intensity-normalized RGB windows with modified POS or CHROM. This yields eight pulse candidates per method.

![The eight B2 overlap-added CHROM candidates before the final filter. Gaps mark missing support.](results/figures/07_chrom_candidates.png)

*The eight B2 overlap-added CHROM candidates before the final filter. Gaps mark missing support.*

### 08 · Signal filtering

Bandpass each finite run and trim edge support before ranking. Filtering attenuates slow variation and high-frequency components.

![B2 overlap-added candidates in grey and final filtered candidates in colour.](results/figures/08_filtering.png)

*B2 overlap-added candidates in grey and final filtered candidates in colour.*

### 09 · Group selection

Rank eligible candidates by spectral concentration times coverage. This selects a supported signal without consulting the contact waveform.

![Full-recording B2 group scores with the selected group highlighted.](results/figures/09_selection.png)

*Full-recording B2 group scores with the selected group highlighted.*

### 10 · Final PPG waveform reconstruction

Retain the selected standardized candidate, its native polarity, timestamps and validity mask. This defines the waveform evaluated against contact PPG.

![The same three-second window of the selected B2 camera waveform in standardized units.](results/figures/10_reconstructed.png)

*The same three-second window of the selected B2 camera waveform in standardized units.*

### Contact waveform agreement

![Nominal and fitted two-dimensional contact agreement densities](results/figures/11_contact_agreement.png)

*B2 reconstruction and contact PPG values on their matched support. Each panel bins the paired standardized values without retaining their time order. The diagonal marks equality. Values beyond ±3 standardized units are outside the displayed range.*

## Experimental results

Across ten recordings, **B2 had the lowest nominal MAE (0.881)** among grouped methods. **B1 had the lowest exploratory fitted MAE (0.695)**. The rank change distinguishes reference agreement on the original time and polarity from agreement after fitting those two quantities.

Within each recording, grouped comparisons intersect the finite samples of A1, A2, B1 and B2. Comparisons with the direct baselines intersect the finite samples of all six included methods. Reference-valid samples further restrict each intersection. Both video masks were recomputed from the saved predictions and matched the corresponding archived masks in all ten recordings. [Evaluation methodology](docs/EVALUATION.md)

### Primary nominal

Zero lag and the recorded contact polarity are fixed. MAE, MSE and RMSE use standardized amplitudes. Matched coverage is the fraction of decoder time evaluated.

| Method | MAE ↓ | MSE ↓ | RMSE ↓ | Pearson r ↑ | Beat F1 ↑ | IBI MAE ↓ (ms) | Coverage ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 1.237 | 2.322 | 1.513 | -0.161 | 0.450 | 67.3 | 94.8% |
| A2 | 1.006 | 1.618 | 1.258 | 0.191 | 0.621 | 75.4 | 94.8% |
| B1 | 1.383 | 2.727 | 1.637 | -0.364 | 0.330 | 27.0 (n=9) | 94.8% |
| B2 | **0.881** | 1.288 | 1.103 | 0.356 | 0.723 | 47.4 | 94.8% |
| Direct modified POS | 1.304 | 2.545 | 1.588 | -0.273 | 0.395 | 67.6 | 94.8% |
| Direct CHROM | 0.924 | 1.396 | 1.163 | 0.302 | 0.687 | 64.7 | 94.8% |

![Nominal results across four grouped methods](results/figures/aggregate_nominal_grouped.png)

### Exploratory fitted

For each method and recording, the fit selects reference lag and polarity using the contact signal being scored. The fit uses only timestamps valid across the entire lag search.

| Method | MAE ↓ | MSE ↓ | RMSE ↓ | Pearson r ↑ | Beat F1 ↑ | IBI MAE ↓ (ms) | Coverage ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 0.868 | 1.271 | 1.109 | 0.365 | 0.737 | 63.5 | 92.1% |
| A2 | 0.866 | 1.244 | 1.097 | 0.378 | 0.709 | 78.0 | 92.1% |
| B1 | **0.695** | 0.834 | 0.891 | 0.583 | 0.851 | 36.6 | 92.1% |
| B2 | 0.711 | 0.861 | 0.908 | 0.569 | 0.821 | 43.8 | 92.1% |
| Direct modified POS | 0.832 | 1.145 | 1.060 | 0.427 | 0.771 | 64.8 | 92.1% |
| Direct CHROM | 0.782 | 1.041 | 1.005 | 0.479 | 0.779 | 59.5 | 92.1% |

![Exploratory fitted results across four grouped methods](results/figures/aggregate_fitted_grouped.png)

Each recording receives equal weight. IBI MAE averages matched consecutive beat intervals, so its defined-recording count may differ from the other metrics. The two tables report grouped rows on four-method support and direct rows on six-method support. The identical masks for this cohort make the grouped rows numerically identical on six-method support. [Nominal six-method chart](results/figures/aggregate_nominal_baselines.png) · [Fitted six-method chart](results/figures/aggregate_fitted_baselines.png) · [Aggregate CSV](results/aggregate_metrics.csv) · [Recording-wise CSV](results/recording_metrics.csv)

### Research findings

Face cropping lowered mean nominal MAE for grouped CHROM and raised it for grouped modified POS. On the six-method support, grouping improved nominal CHROM MAE relative to direct CHROM (0.881 vs 0.924). The corresponding modified POS comparison favoured direct extraction under nominal alignment (1.304 vs 1.383) and grouped extraction after fitting (0.695 vs 0.832).

![Paired MAE deltas for spatial, extractor, and grouping comparisons](results/figures/paired_mae.png)

*Mean within-recording MAE differences in the indicated subtraction order. Negative values favour the method named first. [Paired contrast CSV](results/aggregate_contrasts.csv)*

## Installation and usage

Use **Python 3.13**. New video processing uses Windows Media Foundation (MSMF) through OpenCV, with the original decoder timestamp checks. The metrics and result charts can be inspected directly in this repository.

Replace `OWNER/REPOSITORY` with the address of this repository on GitHub.

```powershell
$RepositoryUrl = 'https://github.com/OWNER/REPOSITORY.git'
git clone $RepositoryUrl rppg-comparative-study
cd rppg-comparative-study
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item dataset/manifest.example.json dataset/manifest.json
```

Edit `dataset/manifest.json` to point to your authorized local recordings. Keep their filenames intact. Contact PPG is needed for evaluation. See [dataset layout and reference format](dataset/README.md).

```powershell
.\.venv\Scripts\python.exe run.py --list-recordings
.\.venv\Scripts\python.exe run.py --all --dry-run

# Run B2 for one recording
.\.venv\Scripts\python.exe run.py --recording example_01 --roi face_roi --method chrom --allow-compute

# Run all four methods for selected recordings
.\.venv\Scripts\python.exe run.py --recordings example_01 example_02 --allow-compute

# Resume the same selection from verified checkpoints
.\.venv\Scripts\python.exe run.py --recordings example_01 example_02 --allow-compute --resume

# Score completed predictions against the local contacts
.\.venv\Scripts\python.exe run.py --recordings example_01 example_02 --evaluate-only

# Render cached B2 stages locally, including spatial frame index 0
.\.venv\Scripts\python.exe run.py --recording example_01 --roi face_roi --method chrom --visualize-only --frame 0

# Regenerate the published aggregate charts without any dataset
.\.venv\Scripts\python.exe run.py --plot-results
```

Use `--cache-only` to verify selected predictions. Face ROI runs also create the matching direct baseline. Generated predictions, contact overlays and local figures go under the ignored `work/` directory. Resume reuses sealed blocks and may reread earlier frames when finishing a partially decoded video.

## Repository structure and technical implementation

| Path | Contents |
| --- | --- |
| [pipeline/](pipeline/) | Numbered stages, recording execution and checkpoint storage |
| [configs/](configs/) and [config.py](config.py) | Execution defaults, the bundled Haar model and frozen numerical settings |
| [dataset/](dataset/) | Local dataset format and an example manifest |
| [evaluation/](evaluation/) | Contact preprocessing, alignment, waveform metrics and beat matching |
| [visualization/](visualization/) | Cached spatial and waveform figures, plus aggregate plots |
| [results/](results/) | Curated figures, recording metrics and aggregate tables |
| [docs/](docs/) | Numerical methods and evaluation policy |
| [tests/](tests/) | Lightweight extraction and alignment tests |
| [run.py](run.py) | Unified command-line entry point |

The pipeline shares each spatial branch's temporal RGB across both extractors. Selection uses only the video signal. [Numbered pipeline and equations](docs/PIPELINE.md) · [Evaluation protocol](docs/EVALUATION.md)

## Limitations and future work

The study has ten recordings, five used during development and five with provisional reference pairing. Physical synchronization and participant independence were unverified across the set. Background, illumination and face-tracking failures can affect the extracted traces. The reference-assisted fit can improve apparent agreement on these recordings and does not establish how the method would perform without a contact reference.

Future work includes a synchronized acquisition protocol, participant-disjoint validation, stronger ROI tracking, and tests across motion, lighting and capture conditions.

## References

- Achanta et al. (2012). *SLIC Superpixels Compared to State-of-the-Art Superpixel Methods.* [IEEE TPAMI](https://doi.org/10.1109/TPAMI.2012.120)
- de Haan and Jeanne (2013). *Robust Pulse Rate From Chrominance-Based rPPG.* [IEEE TBME](https://doi.org/10.1109/TBME.2013.2266196)
- Wang et al. (2017). *Algorithmic Principles of Remote PPG.* [IEEE TBME](https://pubmed.ncbi.nlm.nih.gov/28113245/)
