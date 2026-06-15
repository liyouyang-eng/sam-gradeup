import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(r"D:\sam")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if SCRIPTS_DIR.exists():
    sys.path.insert(0, str(SCRIPTS_DIR))

from make_comparison import make_comparison  # noqa: E402
from run_baseline import ensure_project_folders, load_sam_predictor, run_baseline  # noqa: E402
from run_improved import run_improved  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "prompt_config.json"
IMAGE_GROUPS = ["reflective", "thin_structure", "prompt_sensitive"]


def load_prompt_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Missing prompt config: {CONFIG_PATH}\n"
            "Use scripts/click_point.py to collect points, then edit prompt_config.json."
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_output_name(relative_image_path):
    return (
        relative_image_path.replace("\\", "/")
        .replace("/", "_")
        .rsplit(".", maxsplit=1)[0]
    )


def process_case(relative_image_path, case_config, predictor):
    image_path = PROJECT_ROOT / "images" / relative_image_path
    output_name = safe_output_name(relative_image_path)

    baseline_path = PROJECT_ROOT / "outputs" / "baseline" / f"{output_name}_baseline.png"
    improved_path = PROJECT_ROOT / "outputs" / "improved" / f"{output_name}_improved.png"
    comparison_path = (
        PROJECT_ROOT / "outputs" / "comparison" / f"{output_name}_comparison.png"
    )

    print(f"\nProcessing {relative_image_path}")
    run_baseline(
        image_path=image_path,
        output_path=baseline_path,
        input_point=case_config["baseline_points"],
        input_label=case_config.get("baseline_labels", [1]),
        predictor=predictor,
    )
    run_improved(
        image_path=image_path,
        output_path=improved_path,
        input_point=case_config["improved_points"],
        input_label=case_config.get("improved_labels", [1, 1, 1]),
        predictor=predictor,
    )
    make_comparison(
        image_path=image_path,
        baseline_path=baseline_path,
        improved_path=improved_path,
        output_path=comparison_path,
    )


def main():
    ensure_project_folders()
    config = load_prompt_config()
    predictor = load_sam_predictor()

    processed = 0
    for relative_image_path, case_config in config.items():
        group = Path(relative_image_path).parts[0]
        if group not in IMAGE_GROUPS:
            print(f"Skipping {relative_image_path}: unknown image group '{group}'")
            continue

        process_case(relative_image_path, case_config, predictor)
        processed += 1

    print(f"\nDone. Processed {processed} configured image(s).")


if __name__ == "__main__":
    main()
