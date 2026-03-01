TOUCHABLE — AI Gesture Control System

TOUCHABLE is a real-time AI-powered hand gesture control system that allows you to control your computer using natural hand movements.

Move your cursor, trigger custom actions, and interact with your system — without touching a mouse.

🚀 Features

🖱️ Cursor movement using finger pointing

✊ Gesture-based custom controls

🧠 Custom-trained gesture classifier

⚡ Real-time hand tracking using MediaPipe

🎯 Smooth and optimized performance

🧩 Modular and scalable architecture

🛠️ Tech Stack

Python 3.11

OpenCV

MediaPipe Tasks API

NumPy

Joblib

PyAutoGUI

📂 Project Structure
TOUCHABLE/
│
├── __pycache__/
├── samples/                    # Collected gesture samples
│
├── core.py                     # Shared utilities & hand tracking logic
├── gesture_controller.py       # Main controller (cursor + actions)
├── gesture_trainer.py          # Model training pipeline
├── gesture_classifier.joblib   # Trained ML model
├── gesture_meta.json           # Gesture label metadata
├── hand_landmarker.task        # MediaPipe hand tracking model
│
└── README_v2.md
▶️ Usage
Train Model (If needed)
python gesture_trainer.py
Start Gesture Control System
python gesture_controller.py

Make sure your webcam is enabled before running.

🧠 System Workflow

MediaPipe detects 21 hand landmarks in real time

Landmark data is processed and normalized

Custom ML classifier predicts gesture

Gesture controller triggers system-level actions

🎯 Design Philosophy

TOUCHABLE is built to go beyond basic air-drawing projects.

The focus is on:

Real-world usability

Stable real-time tracking

Clean modular structure

Extensible AI architecture

🔮 Future Scope

Multi-hand gesture detection

Two-hand zoom gestures

Gesture-based window switching

Adaptive AI gesture learning

Integration with VR / AR system
