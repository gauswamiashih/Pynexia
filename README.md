# Pynexia AI Internship Projects

A structured Python repository containing weekly hands-on AI & Computer Vision internship modules.

## Weekly Modules

### [Week 1: Classical AI Foundations, State-Space Search & Problem Solving](./week1-ai-foundations/README.md)
Pure Python (standard library only) implementations of foundational AI algorithms:
- `01-water-jug-problem` — State-space search using Breadth-First Search (BFS)
- `02-rule-based-chatbot` — Text normalization & regex intent matching
- `03-tic-tac-toe-ai` — Unbeatable game AI with Minimax
- `04-maze-solver-astar` — Shortest-path grid solver using A\* & Manhattan distance

### [Week 2: Computer Vision, Facial Analysis & Real-Time Gesture AI](./week2-computer-vision/README.md)
Windows-compatible real-time computer vision applications using OpenCV, MediaPipe, PyTorch/Transformers, and PyAutoGUI:
- `01-face-detection-recognition` — Haar Cascade detection, face registration, and LBPH recognition
- `02-emotion-detection` — Real-time & static-image facial emotion classification (`trpakov/vit-face-expression`)
- `03-human-pose-estimation` — MediaPipe PoseLandmarker skeleton tracking & elbow/knee joint angle math
- `04-ai-virtual-mouse` — Touchless cursor control, pinch clicking, and scrolling via MediaPipe HandLandmarker

### [Week 3: AI-Based Phishing Detection System](./week3-phishing-detection/README.md)
Production-ready ML security system for detecting phishing URLs with lexical/structural/domain feature extraction, model evaluation plots, and a Streamlit web UI:
- `data/generate_dataset.py` — Balanced 2,400-URL dataset generator (`url`, `label`)
- `src/feature_extraction.py` — 16 URL features (lengths, counts, HTTPS, IP, subdomains, entropy, suspicious keywords)
- `src/train_model.py` — Logistic Regression & Random Forest training, metrics, and PNG plots
- `src/predict.py` & `app.py` — Reusable inference module and minimalist Streamlit dashboard
