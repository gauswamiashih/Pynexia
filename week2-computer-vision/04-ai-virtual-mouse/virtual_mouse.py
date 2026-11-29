"""
AI Virtual Mouse using MediaPipe HandLandmarker, OpenCV, and PyAutoGUI.

Controls the system cursor using real-time hand gestures:
  - Index finger up (middle down): Smooth cursor movement
  - Index + Thumb pinch: Left click (with debounce cooldown)
  - Index + Middle pinched together: Double click (with debounce cooldown)
  - Index + Middle up & apart moving vertically: Scroll up / down

Move the mouse to any corner of the screen to trigger PyAutoGUI failsafe,
or press 'q' in the webcam window to quit cleanly.
"""

import argparse
import math
from pathlib import Path
import time
from typing import List, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pyautogui

# Safety settings for PyAutoGUI
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# MediaPipe 21-landmark indices
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_PIP = 18
PINKY_TIP = 20


def ensure_model(model_path: Path = MODEL_PATH) -> Path:
    """Download the MediaPipe Hand Landmarker model if not already cached."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Info] Downloading MediaPipe Hand model to {model_path}...")
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    print("[Info] Download complete.")
    return model_path


def get_finger_states(landmarks) -> List[bool]:
    """
    Determine whether [index, middle, ring, pinky] fingers are raised.

    In image coordinates (y increases downward), a finger is raised when its
    tip landmark is above its PIP joint landmark.
    """
    pairs = [
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ]
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in pairs]


def pixel_distance(
    landmarks, idx1: int, idx2: int, width: int, height: int
) -> Tuple[float, Tuple[int, int], Tuple[int, int]]:
    """Compute pixel Euclidean distance and pixel coordinates between two landmarks."""
    p1 = (int(landmarks[idx1].x * width), int(landmarks[idx1].y * height))
    p2 = (int(landmarks[idx2].x * width), int(landmarks[idx2].y * height))
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return dist, p1, p2


def draw_hand_skeleton(frame_bgr: np.ndarray, hand_landmarks) -> np.ndarray:
    """Draw the 21 hand landmarks and connections onto `frame_bgr`."""
    rgb_canvas = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    vision.drawing_utils.draw_landmarks(
        rgb_canvas,
        hand_landmarks,
        vision.HandLandmarksConnections.HAND_CONNECTIONS,
        landmark_drawing_spec=vision.drawing_utils.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=3
        ),
        connection_drawing_spec=vision.drawing_utils.DrawingSpec(
            color=(255, 255, 255), thickness=2, circle_radius=2
        ),
    )
    return cv2.cvtColor(rgb_canvas, cv2.COLOR_RGB2BGR)


def run_virtual_mouse(
    camera_index: int,
    model_path: Path,
    frame_margin: int,
    smoothening: float,
    pinch_threshold: float,
    click_cooldown: float,
) -> None:
    """Run the webcam hand-gesture virtual mouse loop."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam (index={camera_index}).")

    screen_w, screen_h = pyautogui.size()
    prev_cursor_x, prev_cursor_y = pyautogui.position()
    prev_scroll_y = None
    last_click_time = 0.0
    last_double_click_time = 0.0
    last_timestamp_ms = -1
    prev_time = time.perf_counter()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    print("AI Virtual Mouse active. Press 'q' in the preview window to quit.")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                frame_h, frame_w = frame.shape[:2]

                # Draw active tracking region box
                cv2.rectangle(
                    frame,
                    (frame_margin, frame_margin),
                    (frame_w - frame_margin, frame_h - frame_margin),
                    (255, 180, 0),
                    2,
                )

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = int(time.monotonic() * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                status_text = "Idle (Show Hand)"
                status_color = (200, 200, 200)

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    frame = draw_hand_skeleton(frame, landmarks)

                    index_up, middle_up, ring_up, pinky_up = get_finger_states(landmarks)
                    thumb_index_dist, thumb_pt, index_pt = pixel_distance(
                        landmarks, THUMB_TIP, INDEX_TIP, frame_w, frame_h
                    )
                    index_middle_dist, _, middle_pt = pixel_distance(
                        landmarks, INDEX_TIP, MIDDLE_TIP, frame_w, frame_h
                    )

                    now = time.perf_counter()

                    # 1. Left Click: Index + Thumb pinch
                    if thumb_index_dist < pinch_threshold and not ring_up:
                        cv2.line(frame, thumb_pt, index_pt, (0, 255, 0), 3)
                        cv2.circle(frame, index_pt, 10, (0, 255, 0), cv2.FILLED)
                        status_text = "Gesture: Left Click (Pinch)"
                        status_color = (0, 255, 0)
                        if now - last_click_time >= click_cooldown:
                            pyautogui.click()
                            last_click_time = now
                        prev_scroll_y = None

                    # 2. Double Click: Index + Middle up & pinched together
                    elif (
                        index_up
                        and middle_up
                        and not ring_up
                        and not pinky_up
                        and index_middle_dist < pinch_threshold
                    ):
                        cv2.line(frame, index_pt, middle_pt, (255, 0, 255), 3)
                        status_text = "Gesture: Double Click"
                        status_color = (255, 100, 255)
                        if now - last_double_click_time >= click_cooldown * 1.4:
                            pyautogui.doubleClick()
                            last_double_click_time = now
                        prev_scroll_y = None

                    # 3. Scroll Mode: Index + Middle up & apart moving vertically
                    elif (
                        index_up
                        and middle_up
                        and not ring_up
                        and index_middle_dist >= pinch_threshold
                    ):
                        mid_y = (index_pt[1] + middle_pt[1]) / 2.0
                        status_text = "Gesture: Scroll Mode"
                        status_color = (0, 220, 255)
                        if prev_scroll_y is not None:
                            delta_y = prev_scroll_y - mid_y
                            if abs(delta_y) > 4:
                                pyautogui.scroll(int(delta_y * 4))
                        prev_scroll_y = mid_y

                    # 4. Move Cursor: Only Index finger up
                    elif index_up and not middle_up:
                        prev_scroll_y = None
                        clamped_x = np.clip(
                            index_pt[0], frame_margin, frame_w - frame_margin
                        )
                        clamped_y = np.clip(
                            index_pt[1], frame_margin, frame_h - frame_margin
                        )
                        target_x = np.interp(
                            clamped_x, [frame_margin, frame_w - frame_margin], [0, screen_w - 1]
                        )
                        target_y = np.interp(
                            clamped_y, [frame_margin, frame_h - frame_margin], [0, screen_h - 1]
                        )

                        curr_x = prev_cursor_x + (target_x - prev_cursor_x) / smoothening
                        curr_y = prev_cursor_y + (target_y - prev_cursor_y) / smoothening
                        pyautogui.moveTo(curr_x, curr_y)
                        prev_cursor_x, prev_cursor_y = curr_x, curr_y

                        cv2.circle(frame, index_pt, 10, (255, 180, 0), cv2.FILLED)
                        status_text = "Mode: Move Cursor"
                        status_color = (255, 200, 0)

                    else:
                        prev_scroll_y = None
                        status_text = "Hand Detected (Neutral)"
                else:
                    prev_scroll_y = None

                fps_now = time.perf_counter()
                fps = 1.0 / max(fps_now - prev_time, 1e-6)
                prev_time = fps_now

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f} | {status_text}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    status_color,
                    2,
                )
                cv2.putText(
                    frame,
                    "Press 'q' to quit | Corner = PyAutoGUI Failsafe",
                    (15, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (220, 220, 220),
                    1,
                )

                cv2.imshow("AI Virtual Mouse", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except pyautogui.FailSafeException:
        print("\n[Info] PyAutoGUI fail-safe triggered (cursor moved to corner). Exiting.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse CLI parameters for the AI Virtual Mouse."""
    parser = argparse.ArgumentParser(
        description="Hand-Gesture AI Virtual Mouse using MediaPipe and PyAutoGUI."
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)."
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=100,
        help="Active control box margin in pixels (default: 100).",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=5.0,
        help="Cursor smoothing factor >= 1.0 (default: 5.0).",
    )
    parser.add_argument(
        "--pinch-dist",
        type=float,
        default=35.0,
        help="Pixel distance threshold for pinch clicks (default: 35.0).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.4,
        help="Debounce cooldown in seconds between clicks (default: 0.4).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the AI Virtual Mouse application."""
    args = parse_args()
    model_path = ensure_model()
    run_virtual_mouse(
        camera_index=args.camera,
        model_path=model_path,
        frame_margin=args.margin,
        smoothening=max(1.0, args.smooth),
        pinch_threshold=args.pinch_dist,
        click_cooldown=args.cooldown,
    )


if __name__ == "__main__":
    main()
