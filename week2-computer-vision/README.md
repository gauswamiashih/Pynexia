# Week 2: Computer Vision, Facial Analysis & Real-Time Gesture AI

A clean, Windows-friendly Python internship module focused on real-time computer vision, facial analysis, pose geometry, and touchless gesture control using OpenCV, MediaPipe, PyTorch/Transformers, and PyAutoGUI (without `dlib` or C++ compilation requirements).

## Repository Structure

```text
week2-computer-vision/
├── README.md
├── 01-face-detection-recognition/
│   ├── face_recognition_app.py
│   ├── register_face.py
│   ├── known_faces/
│   ├── requirements.txt
│   └── README.md
├── 02-emotion-detection/
│   ├── emotion_detector.py
│   ├── requirements.txt
│   └── README.md
├── 03-human-pose-estimation/
│   ├── pose_estimator.py
│   ├── requirements.txt
│   └── README.md
└── 04-ai-virtual-mouse/
    ├── virtual_mouse.py
    ├── requirements.txt
    └── README.md
```

## Projects

| # | Project | Core Techniques & Libraries | Entry File |
|---|---------|-----------------------------|------------|
| 1 | [01-face-detection-recognition](./01-face-detection-recognition/README.md) | Haar Cascade Detection & LBPH Recognition (`opencv-contrib-python`) | [`face_recognition_app.py`](./01-face-detection-recognition/face_recognition_app.py) |
| 2 | [02-emotion-detection](./02-emotion-detection/README.md) | Facial Expression Classification (`opencv-python`, `transformers`, `torch`) | [`emotion_detector.py`](./02-emotion-detection/emotion_detector.py) |
| 3 | [03-human-pose-estimation](./03-human-pose-estimation/README.md) | 33-Point Skeleton & Joint Angle Geometry (`mediapipe`, `numpy`) | [`pose_estimator.py`](./03-human-pose-estimation/pose_estimator.py) |
| 4 | [04-ai-virtual-mouse](./04-ai-virtual-mouse/README.md) | 21-Point Hand Tracking & Cursor Control (`mediapipe`, `pyautogui`) | [`virtual_mouse.py`](./04-ai-virtual-mouse/virtual_mouse.py) |

## Quick Start

Install dependencies inside any project folder via `pip install -r requirements.txt` and run the entry script with `python <script>.py`. Press `q` in any OpenCV preview window to exit cleanly.
