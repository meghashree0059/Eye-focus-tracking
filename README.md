# Eye Focus Tracking System 👁️📊

A real-time eye movement tracking system that computes user focus percentage
every 5 seconds using a webcam and computer vision.

## Features
- Real-time eye & face tracking
- Focus percentage calculation
- Alert when focus < 30%
- Session-wise focus report
- Instructor-ready evaluation data

## Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python focus_tracker.py
