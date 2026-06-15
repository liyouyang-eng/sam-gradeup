# SAM CPU Assignment

This folder contains a small CPU-only workflow for the Segment Anything assignment.
It uses the official SAM implementation with the ViT-B checkpoint.

## Project Layout

```text
D:\sam
├── images
│   ├── reflective
│   ├── thin_structure
│   └── prompt_sensitive
├── outputs
│   ├── baseline
│   ├── improved
│   └── comparison
├── weights
│   └── sam_vit_b_01ec64.pth
├── scripts
│   ├── click_point.py
│   ├── run_baseline.py
│   ├── run_improved.py
│   ├── make_comparison.py
│   └── batch_run.py
├── prompt_config.json
└── README.md
```

The scripts create missing folders automatically.

## Setup

Place the ViT-B checkpoint here:

```text
D:\sam\weights\sam_vit_b_01ec64.pth
```

Place the main transparent or reflective object example here:

```text
D:\sam\images\reflective\glass_1.jpg
```

If that file is not found, the single-image scripts also try the existing file:

```text
D:\sam\images\glass1.jpg
```

## Commands

Run from PowerShell:

```powershell
conda activate sam
cd D:\sam
python scripts\click_point.py
python scripts\run_baseline.py
python scripts\run_improved.py
python scripts\make_comparison.py
```

For batch processing:

```powershell
python scripts\batch_run.py
```

## Prompt Points

Use `scripts\click_point.py` to click on the image and print coordinates.
The coordinate format is `[x, y]`, where `x` goes left to right and `y` goes top to bottom.

Baseline uses one positive point:

```python
input_point = np.array([[320, 580]])
input_label = np.array([1])
```

The improved method uses multiple positive points and can include one negative point:

```python
input_point = np.array([[320, 580], [380, 300], [520, 420], [650, 420]])
input_label = np.array([1, 1, 1, 0])
```

Use label `1` for positive points on the object and label `0` for negative points on nearby background.

## Methods

Baseline:

- single positive point prompt
- no post-processing
- best mask selected by SAM score

Improved:

- multiple positive point prompts
- optional negative point prompt
- morphological closing
- morphological opening
- small connected component removal

This improvement is lightweight and CPU-compatible. It does not train or fine-tune SAM.

## Failure Case Notes

Failure type:

```text
Transparent / reflective object segmentation failure
```

Observed problem:

```text
The mask boundary is determined too early. SAM stops at an internal visual boundary
and does not cover the full transparent object.
```

Possible reason:

```text
Transparent materials have weak and ambiguous boundaries. The object's appearance
is strongly affected by reflection and background texture. SAM may treat internal
edges or reflected patterns as object boundaries.
```

Suggested improvement:

```text
Use multiple positive points on different regions of the transparent object. Add a
negative point on nearby background if the mask leaks outside the object. Then
apply morphological post-processing to reduce fragmented regions.
```

## Batch Config

Edit `D:\sam\prompt_config.json` for multiple images:

```json
{
  "reflective/glass_1.jpg": {
    "baseline_points": [[320, 580]],
    "baseline_labels": [1],
    "improved_points": [[320, 580], [380, 300], [520, 420], [650, 420]],
    "improved_labels": [1, 1, 1, 0]
  }
}
```

Supported image groups:

- `reflective`
- `thin_structure`
- `prompt_sensitive`

The batch script saves baseline, improved, and comparison figures for each configured image.
