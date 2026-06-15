import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(r"D:\sam")
SEGMENT_ANYTHING_DIR = PROJECT_ROOT / "segment-anything"
if SEGMENT_ANYTHING_DIR.exists():
    sys.path.insert(0, str(SEGMENT_ANYTHING_DIR))

from segment_anything import SamPredictor, sam_model_registry  # noqa: E402


CHECKPOINT_PATH = PROJECT_ROOT / "weights" / "sam_vit_b_01ec64.pth"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "images" / "reflective" / "glass_1.jpg"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "baseline" / "glass_1_baseline.png"


def ensure_project_folders():
    folders = [
        PROJECT_ROOT / "images" / "reflective",
        PROJECT_ROOT / "images" / "thin_structure",
        PROJECT_ROOT / "images" / "prompt_sensitive",
        PROJECT_ROOT / "outputs" / "baseline",
        PROJECT_ROOT / "outputs" / "improved",
        PROJECT_ROOT / "outputs" / "comparison",
        PROJECT_ROOT / "weights",
        PROJECT_ROOT / "scripts",
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def resolve_default_image():
    if DEFAULT_IMAGE_PATH.exists():
        return DEFAULT_IMAGE_PATH

    fallback = PROJECT_ROOT / "images" / "glass1.jpg"
    if fallback.exists():
        return fallback

    return DEFAULT_IMAGE_PATH


def resize_if_large(image_bgr, points=None, max_width=1200):
    h, w = image_bgr.shape[:2]
    if w <= max_width:
        return image_bgr, points

    scale = max_width / w
    new_h = int(round(h * scale))
    resized = cv2.resize(image_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)

    if points is None:
        return resized, points

    return resized, np.round(points * scale).astype(np.int32)


def show_mask(mask, ax, color=None):
    if color is None:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.55])

    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(coords, labels, ax):
    coords = np.asarray(coords)
    labels = np.asarray(labels)
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]

    if len(pos_points) > 0:
        ax.scatter(
            pos_points[:, 0],
            pos_points[:, 1],
            color="lime",
            marker="*",
            s=220,
            edgecolor="white",
            linewidth=1.2,
            label="positive",
        )

    if len(neg_points) > 0:
        ax.scatter(
            neg_points[:, 0],
            neg_points[:, 1],
            color="red",
            marker="x",
            s=180,
            linewidth=2.0,
            label="negative",
        )


def load_image_rgb(image_path, input_point=None, max_width=1200):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    image_bgr, scaled_points = resize_if_large(
        image_bgr, points=input_point, max_width=max_width
    )
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb, scaled_points


def load_sam_predictor():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing SAM checkpoint: {CHECKPOINT_PATH}")

    print("Loading SAM ViT-B checkpoint on CPU...")
    sam = sam_model_registry["vit_b"](checkpoint=str(CHECKPOINT_PATH))
    sam.to(device="cpu")
    return SamPredictor(sam)


def save_mask_visualization(
    image_rgb, mask, points, labels, score, output_path, title, dpi=200
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    ax.imshow(image_rgb)
    show_mask(mask, ax)
    show_points(points, labels, ax)
    ax.set_title(f"{title}, score={score:.3f}")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def run_baseline(
    image_path=None,
    output_path=None,
    input_point=None,
    input_label=None,
    predictor=None,
    max_width=1200,
):
    ensure_project_folders()
    image_path = Path(image_path) if image_path else resolve_default_image()
    output_path = Path(output_path) if output_path else DEFAULT_OUTPUT_PATH

    if input_point is None:
        input_point = np.array([[320, 580]], dtype=np.int32)
    else:
        input_point = np.asarray(input_point, dtype=np.int32)

    if input_label is None:
        input_label = np.array([1], dtype=np.int32)
    else:
        input_label = np.asarray(input_label, dtype=np.int32)

    image_rgb, scaled_point = load_image_rgb(
        image_path, input_point=input_point, max_width=max_width
    )

    if predictor is None:
        predictor = load_sam_predictor()

    print(f"Running baseline on: {image_path}")
    predictor.set_image(image_rgb)
    masks, scores, _ = predictor.predict(
        point_coords=scaled_point,
        point_labels=input_label,
        multimask_output=True,
    )

    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx]
    best_score = float(scores[best_idx])

    save_mask_visualization(
        image_rgb=image_rgb,
        mask=best_mask,
        points=scaled_point,
        labels=input_label,
        score=best_score,
        output_path=output_path,
        title="Baseline: single-point prompt",
    )

    print(f"Saved baseline result to: {output_path}")
    return output_path, best_score


def main():
    run_baseline()


if __name__ == "__main__":
    main()
