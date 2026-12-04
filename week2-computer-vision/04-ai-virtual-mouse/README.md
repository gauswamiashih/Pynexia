# Project 4: AI Virtual Mouse

## Problem Statement
Control the desktop mouse cursor, click actions, and vertical scrolling entirely through webcam hand gestures in real time.

## Approach & Libraries Used
- **Hand Tracking (`mediapipe` Tasks `HandLandmarker`):** Detects 21 hand landmarks per frame (auto-downloads `hand_landmarker.task` on first run).
- **Coordinate Mapping & Smoothing (`numpy`, `opencv-python`):** Maps the index finger tip (landmark `8`) from an active rectangular region inside the webcam frame to full screen coordinates with linear smoothing to eliminate cursor jitter.
- **System Input & Safety (`pyautogui`):** Executes cursor movement, left click, double click, and scroll events with `pyautogui.FAILSAFE = True` enabled and click debounce cooldowns.

## Setup Instructions

```bash
cd 04-ai-virtual-mouse
pip install -r requirements.txt
```

### Run the Virtual Mouse

```bash
python virtual_mouse.py
```

Optional tuning flags:

```bash
python virtual_mouse.py --camera 0 --margin 100 --smooth 5.0 --pinch-dist 35 --cooldown 0.4
```

## Controls & Gestures
- **Move Cursor**: Raise **Index finger only** (middle finger down) inside the active tracking box.
- **Left Click**: Pinch **Index finger tip + Thumb tip** together (triggers once per cooldown).
- **Double Click**: Raise **Index + Middle fingers** and pinch their tips together.
- **Scroll Up / Down**: Raise **Index + Middle fingers** apart and move your hand vertically.
- **`q`**: Quit cleanly from the preview window.
- **Fail-safe**: Move the cursor to any corner of the screen to trigger `pyautogui.FailSafeException`.

## Expected Output
- Mirrored webcam window showing the 21 hand landmarks, active control boundary box, FPS counter, and live gesture/mode status text.

## Demo Preview

![AI Virtual Mouse Demo](./demo.png)
