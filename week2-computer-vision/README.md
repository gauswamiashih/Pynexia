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

## Quick Start & Run Commands

Install dependencies inside any project folder via `pip install -r requirements.txt` and run the commands below from the `week2-computer-vision/` directory (or `cd` into each folder). Press `q` in any OpenCV preview window to exit cleanly.

### 1. Face Detection & Recognition (`01-face-detection-recognition`)

```bash
pip install -r 01-face-detection-recognition/requirements.txt

# Optional: register a known face from webcam or image
python 01-face-detection-recognition/register_face.py --name Ashish
python 01-face-detection-recognition/register_face.py --name Ashish --image path/to/photo.jpg

# Run live webcam recognition (or static image with --image)
python 01-face-detection-recognition/face_recognition_app.py
python 01-face-detection-recognition/face_recognition_app.py --image path/to/photo.jpg
```

### 2. Facial Emotion Detection (`02-emotion-detection`)

```bash
pip install -r 02-emotion-detection/requirements.txt

# Run live webcam emotion detection (or static image with --image)
python 02-emotion-detection/emotion_detector.py
python 02-emotion-detection/emotion_detector.py --image path/to/face.jpg
```

### 3. Human Pose Estimation (`03-human-pose-estimation`)

```bash
pip install -r 03-human-pose-estimation/requirements.txt

# Run live webcam pose estimation (or video/image/model options)
python 03-human-pose-estimation/pose_estimator.py
python 03-human-pose-estimation/pose_estimator.py --model full
python 03-human-pose-estimation/pose_estimator.py --source path/to/video.mp4
python 03-human-pose-estimation/pose_estimator.py --image path/to/person.jpg
```

### 4. AI Virtual Mouse (`04-ai-virtual-mouse`)

```bash
pip install -r 04-ai-virtual-mouse/requirements.txt

# Run hand-gesture virtual mouse (move cursor to screen corner for PyAutoGUI failsafe)
python 04-ai-virtual-mouse/virtual_mouse.py
```
