"""
Real-Time Facial Emotion Detection using OpenCV + Pretrained ViT Classifier.

Detects faces using OpenCV's Haar Cascade classifier, preprocesses each face
region, and classifies expressions (Angry, Disgust, Fear, Happy, Neutral, Sad,
Surprise) using a pretrained Hugging Face Vision Transformer model
(`trpakov/vit-face-expression`). Supports both live webcam and `--image` mode.
"""

import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
DEFAULT_MODEL_ID = "trpakov/vit-face-expression"

EMOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "happy": (0, 220, 0),
    "neutral": (220, 220, 220),
    "sad": (220, 140, 40),
    "angry": (0, 60, 240),
    "surprise": (0, 220, 255),
    "fear": (200, 80, 220),
    "disgust": (60, 180, 120),
}


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's pretrained Haar Cascade frontal face detector."""
    detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar cascade from: {CASCADE_PATH}")
    return detector


def load_emotion_model(
    model_id: str,
) -> Tuple[AutoImageProcessor, AutoModelForImageClassification, torch.device]:
    """Load pretrained ViT facial expression processor and classification model."""
    print(f"[Info] Loading pretrained emotion model '{model_id}'...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"[Info] Model ready on device: {device}")
    return processor, model, device


def predict_emotion(
    face_bgr: np.ndarray,
    processor: AutoImageProcessor,
    model: AutoModelForImageClassification,
    device: torch.device,
) -> Tuple[str, float]:
    """Classify the facial expression of a cropped BGR face image."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(face_rgb)

    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    best_idx = int(torch.argmax(probs).item())
    confidence = float(probs[best_idx].item()) * 100.0
    label = str(model.config.id2label[best_idx])
    return label, confidence


def detect_and_annotate(
    frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    processor: AutoImageProcessor,
    model: AutoModelForImageClassification,
    device: torch.device,
    cached_predictions: Optional[List[Tuple[int, int, int, int, str, float]]] = None,
    run_inference: bool = True,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, str, float]]]:
    """Detect faces, classify emotions (or reuse cached results), and draw labels."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
    )

    predictions: List[Tuple[int, int, int, int, str, float]] = []
    if run_inference or not cached_predictions:
        for (x, y, w, h) in faces:
            # Add a slight padding around the detected face for better context
            pad = int(0.1 * w)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            emotion, confidence = predict_emotion(face_crop, processor, model, device)
            predictions.append((x, y, w, h, emotion, confidence))
    else:
        # Pair current face boxes with the most recent emotion labels for smooth FPS
        for idx, (x, y, w, h) in enumerate(faces):
            if idx < len(cached_predictions):
                _, _, _, _, emotion, confidence = cached_predictions[idx]
            else:
                emotion, confidence = "Analyzing", 0.0
            predictions.append((x, y, w, h, emotion, confidence))

    for (x, y, w, h, emotion, confidence) in predictions:
        color = EMOTION_COLORS.get(emotion.lower(), (0, 255, 255))
        text = f"{emotion.capitalize()} ({confidence:.1f}%)"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, max(0, y - 32)), (x + w, y), color, cv2.FILLED)
        cv2.putText(
            frame,
            text,
            (x + 6, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

    return frame, predictions


def run_image_mode(
    image_path: Path,
    detector: cv2.CascadeClassifier,
    processor: AutoImageProcessor,
    model: AutoModelForImageClassification,
    device: torch.device,
    output_path: Optional[Path] = None,
) -> None:
    """Detect and classify facial emotions on a single static image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, predictions = detect_and_annotate(
        image, detector, processor, model, device, run_inference=True
    )
    if not predictions:
        print("No faces detected in the image.")
    else:
        for idx, (_, _, _, _, emotion, conf) in enumerate(predictions, start=1):
            print(f"Face {idx}: {emotion.capitalize()} ({conf:.1f}%)")

    if output_path:
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved output image to: {output_path}")

    cv2.imshow("Facial Emotion Detection", annotated)
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam_mode(
    camera_index: int,
    detector: cv2.CascadeClassifier,
    processor: AutoImageProcessor,
    model: AutoModelForImageClassification,
    device: torch.device,
    stride: int,
) -> None:
    """Run real-time emotion recognition on a webcam video stream."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam (index={camera_index}).")

    print("Webcam active. Press 'q' in the preview window to quit.")
    prev_time = time.perf_counter()
    frame_count = 0
    cached_predictions: List[Tuple[int, int, int, int, str, float]] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam. Exiting.")
                break

            frame = cv2.flip(frame, 1)
            run_inf = frame_count % max(1, stride) == 0
            annotated, cached_predictions = detect_and_annotate(
                frame,
                detector,
                processor,
                model,
                device,
                cached_predictions=cached_predictions,
                run_inference=run_inf,
            )
            frame_count += 1

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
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

            cv2.imshow("Facial Emotion Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for emotion detection."""
    parser = argparse.ArgumentParser(
        description="Real-time Facial Emotion Detection with OpenCV and ViT."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a static image for testing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path when using --image.",
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Run emotion model every N frames on webcam for smooth FPS (default: 3).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the Facial Emotion Detection app."""
    args = parse_args()
    detector = load_face_detector()
    processor, model, device = load_emotion_model(args.model)

    if args.image is not None:
        run_image_mode(
            args.image, detector, processor, model, device, args.output
        )
    else:
        run_webcam_mode(
            args.camera, detector, processor, model, device, args.stride
        )


if __name__ == "__main__":
    main()
