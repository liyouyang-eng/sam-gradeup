from pathlib import Path

import cv2
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(r"D:\sam")
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "images" / "reflective" / "glass_1.jpg"
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "outputs" / "baseline" / "glass_1_baseline.png"
DEFAULT_IMPROVED_PATH = PROJECT_ROOT / "outputs" / "improved" / "glass_1_improved.png"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "comparison" / "glass_1_comparison.png"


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


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_comparison(
    image_path=None,
    baseline_path=None,
    improved_path=None,
    output_path=None,
):
    ensure_project_folders()
    image_path = Path(image_path) if image_path else resolve_default_image()
    baseline_path = Path(baseline_path) if baseline_path else DEFAULT_BASELINE_PATH
    improved_path = Path(improved_path) if improved_path else DEFAULT_IMPROVED_PATH
    output_path = Path(output_path) if output_path else DEFAULT_OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = [
        read_rgb(image_path),
        read_rgb(baseline_path),
        read_rgb(improved_path),
    ]
    titles = [
        "Input",
        "Baseline: single point",
        "Improved: multi-point + post-processing",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved comparison result to: {output_path}")
    return output_path


def main():
    make_comparison()


if __name__ == "__main__":
    main()
