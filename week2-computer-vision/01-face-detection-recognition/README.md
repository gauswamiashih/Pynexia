# Project 1: Face Detection & Recognition

## Problem Statement
Detect human faces in real-time webcam video or static images and identify known individuals against a local `known_faces/` directory without requiring heavy C++ build dependencies such as `dlib`.

## Approach & Libraries Used
- **Face Detection (`opencv-contrib-python`):** Uses OpenCV's pretrained `haarcascade_frontalface_default.xml` classifier to locate facial bounding boxes.
- **Face Recognition (`cv2.face.LBPHFaceRecognizer`):** Trains a lightweight Local Binary Patterns Histograms (LBPH) recognizer on histogram-equalized grayscale face crops loaded from `known_faces/`.
- **Face Registration (`register_face.py`):** Captures labeled face samples directly from the webcam or a static image.

## Setup Instructions

```bash
cd 01-face-detection-recognition
pip install -r requirements.txt
```

### Register a Known Face

```bash
# Capture 15 webcam samples for "Ashish"
python register_face.py --name Ashish

# Or register from an existing photo
python register_face.py --name Ashish --image path/to/photo.jpg
```

You can also place images manually inside `known_faces/<PersonName>/` or as `known_faces/<PersonName>.jpg`.

### Run Detection & Recognition

```bash
# Live webcam mode
python face_recognition_app.py

# Static image mode
python face_recognition_app.py --image sample.jpg --output result.jpg
```

## Controls
- **`q`**: Quit the webcam preview window cleanly (in `register_face.py` and `face_recognition_app.py`).
- **Any key**: Close the window in `--image` mode.

## Expected Output
- Live preview window displaying green bounding boxes with `Name (Confidence%)` for recognized faces, orange bounding boxes for `Unknown`, and a real-time FPS counter in the top-left corner.

## Demo Preview

![Face Detection & Recognition Demo](./demo.jpg)
