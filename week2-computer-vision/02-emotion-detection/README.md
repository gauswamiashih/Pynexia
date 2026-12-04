# Project 2: Facial Emotion Detection

## Problem Statement
Detect faces in real-time webcam streams or static images and classify facial expressions (such as Happy, Sad, Angry, Surprise, Neutral, Fear, and Disgust) using a pretrained model.

## Approach & Libraries Used
- **Face Localization (`opencv-python`):** Detects face regions using OpenCV's Haar Cascade detector and extracts padded crops around each face.
- **Emotion Classification (`transformers`, `torch`, `pillow`):** Runs inference with the pretrained Hugging Face Vision Transformer model `trpakov/vit-face-expression` (trained on FER2013) without needing `dlib` or manual model training.
- **Smooth Webcam Playback:** Uses configurable `--stride` frame intervals to balance real-time FPS and classification responsiveness on CPU.

## Setup Instructions

```bash
cd 02-emotion-detection
pip install -r requirements.txt
```

### Run Emotion Detection

```bash
# Live webcam mode
python emotion_detector.py

# Static image mode
python emotion_detector.py --image face.jpg --output emotion_result.jpg
```

> **Note:** On the first run, `transformers` downloads the pretrained `trpakov/vit-face-expression` weights to the local Hugging Face cache.

## Controls
- **`q`**: Quit the webcam preview window cleanly.
- **Any key**: Close the preview window when running with `--image`.

## Expected Output
- Color-coded bounding boxes around each detected face, labeled with the predicted emotion and confidence percentage (e.g., `Happy (94.2%)`), alongside a live FPS overlay.

## Demo Preview

![Facial Emotion Detection Demo](./demo.jpg)
