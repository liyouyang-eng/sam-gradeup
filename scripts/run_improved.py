import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np


matplotlib.use("Agg")

PROJECT_ROOT = Path(r"D:\sam")
SEGMENT_ANYTHING_DIR = PROJECT_ROOT / "segment-anything"
if SEGMENT_ANYTHING_DIR.exists():
    sys.path.insert(0, str(SEGMENT_ANYTHING_DIR))

from run_baseline import (  # noqa: E402
    DEFAULT_IMAGE_PATH,
    ensure_project_folders,
    load_image_rgb,
    load_sam_predictor,
    resolve_default_image,
    save_mask_visualization,
)


DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "improved" / "glass_1_improved.png"


def post_process_mask(mask, kernel_size=5, min_area=300):
    mask_uint8 = mask.astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_uint8, connectivity=8
    )

    refined = np.zeros_like(mask_uint8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            refined[labels == i] = 255

    return refined > 0


def run_improved(
    image_path=None,
    output_path=None,
    input_point=None,
    input_label=None,
    predictor=None,
    max_width=1200,
    kernel_size=5,
    min_area=300,
):
    ensure_project_folders()
    image_path = Path(image_path) if image_path else resolve_default_image()
    output_path = Path(output_path) if output_path else DEFAULT_OUTPUT_PATH

    if input_point is None:
        input_point = np.array(
            [
                [320, 580],
                [380, 300],
                [520, 420],
                [650, 420],
            ],
            dtype=np.int32,
        )
    else:
        input_point = np.asarray(input_point, dtype=np.int32)

    if input_label is None:
        input_label = np.array([1, 1, 1, 0], dtype=np.int32)
    else:
        input_label = np.asarray(input_label, dtype=np.int32)

    image_rgb, scaled_point = load_image_rgb(
        image_path, input_point=input_point, max_width=max_width
    )

    if predictor is None:
        predictor = load_sam_predictor()

    print(f"Running improved method on: {image_path}")
    predictor.set_image(image_rgb)
    masks, scores, _ = predictor.predict(
        point_coords=scaled_point,
        point_labels=input_label,
        multimask_output=True,
    )

    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx]
    best_score = float(scores[best_idx])
    refined_mask = post_process_mask(
        best_mask, kernel_size=kernel_size, min_area=min_area
    )

    save_mask_visualization(
        image_rgb=image_rgb,
        mask=refined_mask,
        points=scaled_point,
        labels=input_label,
        score=best_score,
        output_path=output_path,
        title="Improved: multi-point + post-processing",
    )

    print(f"Saved improved result to: {output_path}")
    return output_path, best_score


def main():
    if not DEFAULT_IMAGE_PATH.exists():
        print(
            "Default reflective image was not found. "
            "The script will use D:\\sam\\images\\glass1.jpg if available."
        )
    run_improved()


if __name__ == "__main__":
    main()
