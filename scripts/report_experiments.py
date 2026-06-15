import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(r"D:\sam")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if SCRIPTS_DIR.exists():
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_baseline import (  # noqa: E402
    ensure_project_folders,
    load_image_rgb,
    load_sam_predictor,
    run_baseline,
)
from run_improved import post_process_mask, run_improved  # noqa: E402
from make_comparison import make_comparison  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "outputs" / "report"


CASES = {
    "reflective_glass": {
        "source": PROJECT_ROOT / "images" / "reflective" / "glass_1.jpg",
        "image": PROJECT_ROOT / "images" / "reflective" / "glass_1.jpg",
        "baseline_points": [[415, 160]],
        "baseline_labels": [1],
        "improved_points": [[410, 155], [425, 240], [438, 330], [448, 390]],
        "improved_labels": [1, 1, 1, 0],
        "kernel_size": 5,
        "min_area": 300,
    },
    "thin_lighthouse": {
        "source": PROJECT_ROOT
        / "MobileSAM"
        / "MobileSAMv2"
        / "test_images"
        / "1.jpg",
        "image": PROJECT_ROOT / "images" / "thin_structure" / "lighthouse_arches.jpg",
        "baseline_points": [[520, 850]],
        "baseline_labels": [1],
        "improved_points": [[355, 835], [520, 850], [685, 835], [530, 650]],
        "improved_labels": [1, 1, 1, 0],
        "kernel_size": 3,
        "min_area": 500,
    },
    "prompt_truck": {
        "source": PROJECT_ROOT / "segment-anything" / "notebooks" / "images" / "truck.jpg",
        "image": PROJECT_ROOT / "images" / "prompt_sensitive" / "truck.jpg",
        "baseline_points": [[1020, 645]],
        "baseline_labels": [1],
        "improved_points": [[360, 610], [850, 610], [1320, 650], [900, 300]],
        "improved_labels": [1, 1, 1, 0],
        "kernel_size": 5,
        "min_area": 500,
        "sensitivity_points": {
            "door": [[1020, 545]],
            "front edge": [[1500, 560]],
            "rear window": [[640, 435]],
        },
    },
}


def copy_case_images():
    ensure_project_folders()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for case in CASES.values():
        src = case["source"]
        dst = case["image"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)


def run_before_after_cases(predictor):
    summary = {}

    for case_name, case in CASES.items():
        image_path = case["image"]
        baseline_path = PROJECT_ROOT / "outputs" / "baseline" / f"{case_name}_baseline.png"
        improved_path = PROJECT_ROOT / "outputs" / "improved" / f"{case_name}_improved.png"
        comparison_path = (
            PROJECT_ROOT / "outputs" / "comparison" / f"{case_name}_comparison.png"
        )

        _, baseline_score = run_baseline(
            image_path=image_path,
            output_path=baseline_path,
            input_point=case["baseline_points"],
            input_label=case["baseline_labels"],
            predictor=predictor,
        )
        _, improved_score = run_improved(
            image_path=image_path,
            output_path=improved_path,
            input_point=case["improved_points"],
            input_label=case["improved_labels"],
            predictor=predictor,
            kernel_size=case["kernel_size"],
            min_area=case["min_area"],
        )
        make_comparison(
            image_path=image_path,
            baseline_path=baseline_path,
            improved_path=improved_path,
            output_path=comparison_path,
        )

        report_copy = REPORT_DIR / f"{case_name}_comparison.png"
        shutil.copyfile(comparison_path, report_copy)
        summary[case_name] = {
            "baseline_score": baseline_score,
            "improved_score": improved_score,
            "comparison": str(report_copy),
        }

    return summary


def show_mask(mask, ax, color=None):
    if color is None:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.55])
    h, w = mask.shape[-2:]
    ax.imshow(mask.reshape(h, w, 1) * color.reshape(1, 1, -1))


def show_points(coords, ax):
    coords = np.asarray(coords)
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        color="lime",
        marker="*",
        s=180,
        edgecolor="white",
        linewidth=1.1,
    )


def run_prompt_sensitivity(predictor):
    case = CASES["prompt_truck"]
    image_path = case["image"]
    image_rgb, _ = load_image_rgb(image_path, max_width=1200)
    predictor.set_image(image_rgb)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    scores = {}

    for ax, (name, point_list) in zip(axes, case["sensitivity_points"].items()):
        point = np.asarray(point_list, dtype=np.int32)
        label = np.asarray([1], dtype=np.int32)
        masks, score_values, _ = predictor.predict(
            point_coords=point,
            point_labels=label,
            multimask_output=True,
        )
        best_idx = int(np.argmax(score_values))
        mask = masks[best_idx]
        score = float(score_values[best_idx])
        scores[name] = score

        ax.imshow(image_rgb)
        show_mask(mask, ax)
        show_points(point, ax)
        ax.set_title(f"{name} point, score={score:.3f}")
        ax.axis("off")

    plt.tight_layout()
    output_path = REPORT_DIR / "prompt_sensitivity_truck.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"scores": scores, "figure": str(output_path)}


def main():
    copy_case_images()
    predictor = load_sam_predictor()

    summary = run_before_after_cases(predictor)
    summary["prompt_sensitivity"] = run_prompt_sensitivity(predictor)

    summary_path = REPORT_DIR / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved report figures and summary to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
