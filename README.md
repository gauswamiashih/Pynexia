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

### Week 3: Machine Learning, Deep Learning & Predictive Systems
All 4 Week 3 assignments implemented in Python:
1. [**Recommendation System**](./week3-recommendation-system/README.md) (`week3-recommendation-system/`) — User-Based CF, Item-Based CF, and `TruncatedSVD` Matrix Factorization
2. [**Image Captioning**](./week3-image-captioning/README.md) (`week3-image-captioning/`) — ResNet-50 visual feature extraction + `vit-gpt2` sequence decoder with side-by-side caption display
3. [**AI-Based Phishing Detection System**](./week3-phishing-detection/README.md) (`week3-phishing-detection/`) — 16 URL features, Logistic Regression / Random Forest, evaluation plots, and Streamlit web UI
4. [**AI PowerPoint Generator**](./week3-ai-powerpoint-generator/README.md) (`week3-ai-powerpoint-generator/`) — Topic-to-slide outline structuring and styled `.pptx` export via `python-pptx`
