"""
Real-Time Human Pose Estimation using MediaPipe PoseLandmarker and OpenCV.

Detects 33 full-body pose landmarks (image + 3D world coordinates), draws the
connected skeleton (color-coded left/right landmarks), displays mean landmark
visibility, and computes real-time joint angles (elbows & knees) using vector
geometry. Supports live webcam, video files, and static images.
"""

import argparse
from pathlib import Path
import time
from typing import Dict, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
PoseLandmark = mp.tasks.vision.PoseLandmark
PoseConnections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
drawing_utils = mp.tasks.vision.drawing_utils

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/"
        "resolve/main/pose_landmarker_lite.task",
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/"
        "resolve/main/pose_landmarker_full.task",
    ),
    "heavy": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy/"
        "resolve/main/pose_landmarker_heavy.task",
    ),
}


def ensure_model(variant: str = "lite") -> Path:
    """Download the requested MediaPipe Pose Landmarker `.task` bundle if missing."""
    model_path = MODEL_DIR / f"pose_landmarker_{variant}.task"
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None
    for url in MODEL_VARIANTS[variant]:
        try:
            print(f"[Info] Downloading MediaPipe Pose ({variant}) model to {model_path}...")
            urllib.request.urlretrieve(url, str(model_path))
            print("[Info] Download complete.")
            return model_path
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to download '{variant}' pose model: {last_error}")


def calculate_angle(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
) -> float:
    """
    Calculate the interior angle (in degrees, 0-180) at vertex `b` formed by a-b-c.
    """
    ba = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    bc = np.array(c, dtype=np.float64) - np.array(b, dtype=np.float64)

    radians = np.arctan2(bc[1], bc[0]) - np.arctan2(ba[1], ba[0])
    angle = float(np.abs(np.degrees(radians)))
    if angle > 180.0:
        angle = 360.0 - angle
    return angle


def extract_joint_angles(
    landmarks, frame_width: int, frame_height: int, min_visibility: float = 0.5
) -> Dict[str, Tuple[Tuple[int, int], float]]:
    """
    Compute elbow and knee angles from detected pose landmarks.

    Returns a mapping of joint_name -> ((pixel_x, pixel_y), angle_degrees).
    """
    joint_triplets = {
        "L.Elbow": (
            PoseLandmark.LEFT_SHOULDER,
            PoseLandmark.LEFT_ELBOW,
            PoseLandmark.LEFT_WRIST,
        ),
        "R.Elbow": (
            PoseLandmark.RIGHT_SHOULDER,
            PoseLandmark.RIGHT_ELBOW,
            PoseLandmark.RIGHT_WRIST,
        ),
        "L.Knee": (
            PoseLandmark.LEFT_HIP,
            PoseLandmark.LEFT_KNEE,
            PoseLandmark.LEFT_ANKLE,
        ),
        "R.Knee": (
            PoseLandmark.RIGHT_HIP,
            PoseLandmark.RIGHT_KNEE,
            PoseLandmark.RIGHT_ANKLE,
        ),
    }

    results: Dict[str, Tuple[Tuple[int, int], float]] = {}
    for name, (a_idx, b_idx, c_idx) in joint_triplets.items():
        lm_a = landmarks[a_idx.value]
        lm_b = landmarks[b_idx.value]
        lm_c = landmarks[c_idx.value]

        if (
            (lm_a.visibility or 0.0) < min_visibility
            or (lm_b.visibility or 0.0) < min_visibility
            or (lm_c.visibility or 0.0) < min_visibility
        ):
            continue

        pt_a = (lm_a.x * frame_width, lm_a.y * frame_height)
        pt_b = (lm_b.x * frame_width, lm_b.y * frame_height)
        pt_c = (lm_c.x * frame_width, lm_c.y * frame_height)

        angle = calculate_angle(pt_a, pt_b, pt_c)
        results[name] = ((int(pt_b[0]), int(pt_b[1])), angle)

    return results


def build_landmark_styles() -> Dict[int, drawing_utils.DrawingSpec]:
    """Color left-side (odd) landmarks teal and right-side (even) landmarks blue."""
    styles: Dict[int, drawing_utils.DrawingSpec] = {
        0: drawing_utils.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=4)
    }
    for idx in range(1, 33):
        # In RGB: odd = Teal (0, 180, 160), even = Blue (50, 130, 246)
        color = (0, 180, 160) if idx % 2 == 1 else (50, 130, 246)
        styles[idx] = drawing_utils.DrawingSpec(color=color, thickness=2, circle_radius=4)
    return styles


LANDMARK_STYLES = build_landmark_styles()


def draw_pose_and_angles(
    frame_bgr: np.ndarray, result: mp.tasks.vision.PoseLandmarkerResult
) -> np.ndarray:
    """Render the pose skeleton, visibility metric, and joint angles onto `frame_bgr`."""
    if not result.pose_landmarks:
        return frame_bgr

    height, width = frame_bgr.shape[:2]
    rgb_canvas = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    for pose_landmarks in result.pose_landmarks:
        drawing_utils.draw_landmarks(
            rgb_canvas,
            pose_landmarks,
            PoseConnections,
            landmark_drawing_spec=LANDMARK_STYLES,
            connection_drawing_spec=drawing_utils.DrawingSpec(
                color=(235, 235, 235), thickness=2, circle_radius=2
            ),
        )

    annotated = cv2.cvtColor(rgb_canvas, cv2.COLOR_RGB2BGR)

    # Display mean visibility and joint angles for the primary detected person
    primary_landmarks = result.pose_landmarks[0]
    mean_vis = float(
        np.mean([(lm.visibility or 0.0) for lm in primary_landmarks]) * 100.0
    )
    cv2.putText(
        annotated,
        f"33 Landmarks | Mean Visibility: {mean_vis:.0f}%",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 180),
        2,
    )

    angles = extract_joint_angles(primary_landmarks, width, height)
    for idx, (joint_name, ((px, py), deg)) in enumerate(angles.items()):
        cv2.putText(
            annotated,
            f"{deg:.0f} deg",
            (px + 8, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            annotated,
            f"{joint_name}: {deg:.1f} deg",
            (15, 90 + idx * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 220, 100),
            2,
        )

    return annotated


def run_image_mode(
    image_path: Path,
    model_path: Path,
    num_poses: int,
    min_confidence: float,
    output_path: Optional[Path] = None,
) -> None:
    """Run pose estimation on a single static image using RunningMode.IMAGE."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=min_confidence,
        min_pose_presence_confidence=min_confidence,
    )
    with PoseLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image.create_from_file(str(image_path))
        result = landmarker.detect(mp_image)

    annotated = draw_pose_and_angles(image, result)
    if output_path:
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved pose output to: {output_path}")

    cv2.imshow("Human Pose Estimation", annotated)
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video_mode(
    source: str, model_path: Path, num_poses: int, min_confidence: float
) -> None:
    """Run real-time pose estimation on a webcam index or video file."""
    cap_source: object = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=min_confidence,
        min_pose_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )

    print("Pose estimation active. Press 'q' in the preview window to quit.")
    prev_time = time.perf_counter()
    last_timestamp_ms = -1

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if isinstance(cap_source, int):
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = int(time.monotonic() * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                annotated = draw_pose_and_angles(frame, result)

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

                cv2.imshow("Human Pose Estimation", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for pose estimation."""
    parser = argparse.ArgumentParser(
        description="Real-Time Human Pose Estimation with MediaPipe PoseLandmarker."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index (e.g. '0') or path to a video file (default: '0').",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a static image instead of video/webcam.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output image path when using --image.",
    )
    parser.add_argument(
        "--model",
        choices=("lite", "full", "heavy"),
        default="lite",
        help="MediaPipe Pose Landmarker model variant (default: lite).",
    )
    parser.add_argument(
        "--num-poses",
        type=int,
        default=1,
        help="Maximum number of poses to detect (default: 1).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum detection/presence/tracking confidence [0.0-1.0] (default: 0.5).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the Human Pose Estimation app."""
    args = parse_args()
    model_path = ensure_model(args.model)

    if args.image is not None:
        run_image_mode(
            args.image, model_path, args.num_poses, args.min_confidence, args.output
        )
    else:
        run_video_mode(args.source, model_path, args.num_poses, args.min_confidence)


if __name__ == "__main__":
    main()
