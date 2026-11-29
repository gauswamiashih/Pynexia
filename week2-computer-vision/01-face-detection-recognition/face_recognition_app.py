"""
Face Detection & Recognition App using OpenCV Haar Cascades and LBPH.

Supports live webcam feeds (default) as well as static image files via --image.
Known faces are loaded from the `known_faces/` directory (subfolders per person
or flat `<name>.jpg` files).
"""

import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KNOWN_DIR = BASE_DIR / "known_faces"
CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FACE_SIZE = (200, 200)


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's pretrained Haar Cascade frontal face detector."""
    detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar cascade from: {CASCADE_PATH}")
    return detector


def load_known_faces(
    known_dir: Path, detector: cv2.CascadeClassifier
) -> Tuple[Optional[cv2.face_LBPHFaceRecognizer], Dict[int, str]]:
    """
    Scan `known_dir` for labeled face images and train an LBPH face recognizer.

    Folder conventions supported:
      - `known_dir/<PersonName>/<image>.jpg`
      - `known_dir/<PersonName>.jpg`
    """
    if not known_dir.exists():
        known_dir.mkdir(parents=True, exist_ok=True)
        return None, {}

    samples: List[np.ndarray] = []
    labels: List[int] = []
    label_to_name: Dict[int, str] = {}
    name_to_label: Dict[str, int] = {}

    def get_label(person_name: str) -> int:
        if person_name not in name_to_label:
            idx = len(name_to_label)
            name_to_label[person_name] = idx
            label_to_name[idx] = person_name
        return name_to_label[person_name]

    image_entries: List[Tuple[str, Path]] = []
    for item in sorted(known_dir.iterdir()):
        if item.is_dir():
            for img_path in sorted(item.iterdir()):
                if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    image_entries.append((item.name, img_path))
        elif item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            image_entries.append((item.stem, item))

    for person_name, img_path in image_entries:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        if len(faces) > 0:
            # Use the largest detected face in the reference image
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            face_roi = gray[y : y + h, x : x + w]
        else:
            # Fallback if the saved image is already a tight face crop
            face_roi = gray

        resized = cv2.resize(face_roi, FACE_SIZE)
        resized = cv2.equalizeHist(resized)
        samples.append(resized)
        labels.append(get_label(person_name))

    if not samples:
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(samples, np.array(labels, dtype=np.int32))
    return recognizer, label_to_name


def annotate_faces(
    frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    recognizer: Optional[cv2.face_LBPHFaceRecognizer],
    label_to_name: Dict[int, str],
    threshold: float,
) -> np.ndarray:
    """Detect faces in `frame`, predict identities with LBPH, and draw overlays."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        label_text = "Unknown"
        box_color = (0, 165, 255)  # Orange for unknown faces

        if recognizer is not None:
            roi = cv2.resize(gray[y : y + h, x : x + w], FACE_SIZE)
            roi = cv2.equalizeHist(roi)
            pred_label, distance = recognizer.predict(roi)

            # Lower LBPH distance indicates a closer match
            if distance <= threshold and pred_label in label_to_name:
                name = label_to_name[pred_label]
                confidence = max(0.0, min(100.0, 100.0 - (distance / threshold) * 40.0))
                label_text = f"{name} ({confidence:.0f}%)"
                box_color = (0, 220, 0)  # Green for recognized faces
            else:
                label_text = f"Unknown (dist: {distance:.1f})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
        cv2.rectangle(frame, (x, max(0, y - 30)), (x + w, y), box_color, cv2.FILLED)
        cv2.putText(
            frame,
            label_text,
            (x + 6, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

    return frame


def run_image_mode(
    image_path: Path,
    detector: cv2.CascadeClassifier,
    recognizer: Optional[cv2.face_LBPHFaceRecognizer],
    label_to_name: Dict[int, str],
    threshold: float,
    output_path: Optional[Path] = None,
) -> None:
    """Run face detection and recognition on a single static image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated = annotate_faces(image, detector, recognizer, label_to_name, threshold)
    if output_path:
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved annotated image to: {output_path}")

    cv2.imshow("Face Detection & Recognition", annotated)
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam_mode(
    camera_index: int,
    detector: cv2.CascadeClassifier,
    recognizer: Optional[cv2.face_LBPHFaceRecognizer],
    label_to_name: Dict[int, str],
    threshold: float,
) -> None:
    """Run real-time face detection and recognition from a webcam stream."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam (index={camera_index}).")

    print("Webcam active. Press 'q' in the preview window to quit.")
    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam. Exiting.")
                break

            frame = cv2.flip(frame, 1)
            annotated = annotate_faces(
                frame, detector, recognizer, label_to_name, threshold
            )

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Known: {len(label_to_name)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                annotated,
                "Press 'q' to quit",
                (15, annotated.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 220, 220),
                1,
            )

            cv2.imshow("Face Detection & Recognition", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse command-line options for webcam or static image recognition."""
    parser = argparse.ArgumentParser(
        description="Real-time Face Detection & Recognition with OpenCV LBPH."
    )
    parser.add_argument(
        "--known-dir",
        type=Path,
        default=DEFAULT_KNOWN_DIR,
        help="Path to folder containing known face images (default: known_faces/).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a static image instead of using the webcam.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save annotated output when using --image.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=75.0,
        help="LBPH distance threshold; lower is stricter (default: 75.0).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the Face Detection & Recognition app."""
    args = parse_args()
    detector = load_face_detector()
    recognizer, label_to_name = load_known_faces(args.known_dir, detector)

    if recognizer is None:
        print(
            f"[Info] No training faces found in '{args.known_dir}'. "
            "Faces will be marked as 'Unknown'.\n"
            "       Run `python register_face.py --name YourName` to register a face."
        )
    else:
        names = ", ".join(label_to_name.values())
        print(f"[Info] Loaded {len(label_to_name)} identity(ies): {names}")

    if args.image is not None:
        run_image_mode(
            args.image, detector, recognizer, label_to_name, args.threshold, args.output
        )
    else:
        run_webcam_mode(
            args.camera, detector, recognizer, label_to_name, args.threshold
        )


if __name__ == "__main__":
    main()
