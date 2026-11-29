"""
Helper utility to register a person's face into `known_faces/<name>/`.

Supports capturing samples from a live webcam feed or importing from an existing
image file via --image.
"""

import argparse
from pathlib import Path
import time

import cv2

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KNOWN_DIR = BASE_DIR / "known_faces"
CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def capture_from_webcam(
    name: str, output_dir: Path, samples: int, camera_index: int
) -> None:
    """Capture `samples` face images from the webcam and save them to `output_dir`."""
    detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar cascade from: {CASCADE_PATH}")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam (index={camera_index}).")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    last_capture = 0.0

    print(
        f"Capturing {samples} face samples for '{name}'. "
        "Look at the camera; press 'q' to cancel early."
    )

    try:
        while saved < samples:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80)
            )

            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)

                now = time.perf_counter()
                if now - last_capture >= 0.25:
                    crop = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                    file_path = output_dir / f"{name}_{saved + 1:02d}.jpg"
                    cv2.imwrite(str(file_path), crop)
                    saved += 1
                    last_capture = now

            cv2.putText(
                frame,
                f"Registering '{name}': {saved}/{samples}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Register Face", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} sample(s) to {output_dir}")


def register_from_image(name: str, image_path: Path, output_dir: Path) -> None:
    """Extract the largest face from a static image and save it for `name`."""
    detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        raise ValueError(f"No face detected in {image_path}")

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    crop = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{name}_{image_path.stem}.jpg"
    cv2.imwrite(str(target), crop)
    print(f"Registered face for '{name}' -> {target}")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for face registration."""
    parser = argparse.ArgumentParser(
        description="Register a face into known_faces/ for LBPH recognition."
    )
    parser.add_argument(
        "--name", required=True, help="Person's name (used as folder and display label)."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of webcam samples to capture (default: 15).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional static image path instead of capturing from webcam.",
    )
    parser.add_argument(
        "--known-dir",
        type=Path,
        default=DEFAULT_KNOWN_DIR,
        help="Destination known_faces directory.",
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)."
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for registering a known face."""
    args = parse_args()
    safe_name = args.name.strip()
    if not safe_name:
        raise ValueError("--name must not be empty.")

    person_dir = args.known_dir / safe_name
    if args.image is not None:
        register_from_image(safe_name, args.image, person_dir)
    else:
        capture_from_webcam(safe_name, person_dir, args.samples, args.camera)


if __name__ == "__main__":
    main()
