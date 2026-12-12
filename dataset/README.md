# Local dataset layout

The ten study recordings and their contacts remain in the research archive. The public result tables use recording IDs R01–R10. To process your own authorized data, copy [the example manifest](manifest.example.json) to `dataset/manifest.json` and edit it to match your existing names and paths.

```text
dataset/
  manifest.json
  example_01/
    vid.avi
    ground_truth.txt
  example_02/
    vid.avi
    ground_truth.txt
```

The schema uses `schema_version: 1` and a `recordings` array. Each entry has a unique `recording` ID and repository-relative `video` and `ground_truth` paths. The ID can contain letters, digits, underscores and hyphens. The paths can preserve your filenames. Keep local data under `dataset/` so Git excludes it.

On Windows, use video supported by the OpenCV MSMF backend. The decoder checks frame count, static image dimensions, positive FPS above 7 Hz, and monotonic, near-regular timestamps. The face branch needs enough valid face regions during the first two seconds to fit eight colour prototypes.

For reference evaluation, save exactly three whitespace-delimited numeric rows of equal length in the contact text file.

1. Contact PPG samples.
2. Auxiliary heart-rate values. The parser reads the row for format compatibility.
3. Nondecreasing timestamps in seconds. The median unique timestamp spacing must be 0.01–0.10 seconds.

Use clocks with documented acquisition alignment if available. The evaluator evaluates lag relative to separately zeroed time origins. See [evaluation methodology](../docs/EVALUATION.md) for data gaps and alignment.
