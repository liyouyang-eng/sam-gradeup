from pathlib import Path

import cv2


PROJECT_ROOT = Path(r"D:\sam")
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "images" / "reflective" / "glass_1.jpg"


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


def main():
    ensure_project_folders()
    image_path = resolve_default_image()

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {image_path}\n"
            "Update image_path in scripts/click_point.py or place an image there."
        )

    window_name = "Click prompt point - press ESC to exit"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Clicked point: x={x}, y={y}")
            print(f"Coordinate format: [{x}, {y}]")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print(f"Image: {image_path}")
    print("Left-click on the target object to print a prompt coordinate.")
    print("Press ESC to exit.")

    while True:
        cv2.imshow(window_name, image)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
