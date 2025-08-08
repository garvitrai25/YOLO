# Intelligent Stick for Visually Impaired

A real-time object detection and voice feedback system designed to assist visually impaired individuals in navigating their surroundings.

## Features
- Real-time object detection using YOLOv8
- Voice commands for querying detected objects
- Natural language descriptions of object locations
- Distance estimation for known objects
- Priority-based announcements for important objects
- Haptic feedback for close obstacles

## Requirements
- Python 3.8+
- OpenCV
- YOLOv8
- PyAudio
- SpeechRecognition
- pyttsx3

## Installation
1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Download the YOLOv8 model (will be downloaded automatically on first run)

## Usage
Run the program:
```bash
python3 yolo_detection.py
```

### Voice Commands
- "What do you see?"
- "Do you see any [object]?"
- "Are there any [object] nearby?"

### Object Priorities
- High Priority: People, cars, bicycles, motorcycles, buses, trucks
- Medium Priority: Chairs, tables, sofas, potted plants, beds, dining tables
- Low Priority: Other objects

## Hardware Requirements
- Camera (USB or built-in)
- Microphone
- Speaker
- Processing unit (Raspberry Pi Zero 2 W recommended)
# YOLO
