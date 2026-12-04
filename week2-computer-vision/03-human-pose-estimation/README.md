# Project 3: Human Pose Estimation

## Problem Statement
Detect key human body landmarks in real time, render the connected body skeleton, and compute continuous joint angles (elbows and knees) across video frames or images.

## Approach & Libraries Used
- **Landmark Detection (`mediapipe` Tasks `PoseLandmarker`):** Uses `mp.tasks.BaseOptions` and `mp.tasks.vision.PoseLandmarker` (`IMAGE` and `VIDEO` running modes) to detect 33 body landmarks including shoulders (`11`, `12`), elbows (`13`, `14`), wrists (`15`, `16`), hips (`23`, `24`), knees (`25`, `26`), and ankles (`27`, `28`). Automatically downloads the `lite`, `full`, or `heavy` `.task` bundle on first run.
- **Joint Angle Math (`numpy`):** Computes interior angles between three joint points using `np.arctan2` vector geometry in `calculate_angle`.
- **Skeleton Visualization (`opencv-python` + MediaPipe `drawing_utils`):** Color-codes left (odd) landmarks teal and right (even) landmarks blue, displays mean landmark visibility %, overlays per-joint degree annotations near elbows/knees, and shows a live summary HUD.

## Setup Instructions

```bash
cd 03-human-pose-estimation
pip install -r requirements.txt
```

### Run Pose Estimation

```bash
# Live webcam (default source 0, lite model)
python pose_estimator.py

# Use the full or heavy model bundle
python pose_estimator.py --model full

# Video file input
python pose_estimator.py --source path/to/video.mp4

# Static image input
python pose_estimator.py --image person.jpg --output pose_result.jpg
```

## Controls
- **`q`**: Quit the webcam or video playback window cleanly.
- **Any key**: Close the window in `--image` mode.

## Expected Output
- Live video feed with green landmark dots, white skeletal connections, degree labels drawn beside visible elbow and knee joints, and a top-left HUD displaying FPS and exact joint angles.

## Demo Preview

![Human Pose Estimation Demo](./demo.jpg)
