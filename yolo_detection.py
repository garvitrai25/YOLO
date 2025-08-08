import math
import sys
import time

import cv2
import numpy as np
import pyttsx3
import speech_recognition as sr
from ultralytics import YOLO

# Initialize YOLO model
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')
print("Model loaded successfully!")

# Enhanced priority levels with more specific categories
PRIORITY_HIGH = [
    'person', 'car', 'bus', 'motorcycle', 'bicycle', 'truck',
    'traffic light', 'stop sign', 'fire hydrant'
]
PRIORITY_MEDIUM = [
    'chair', 'couch', 'dining table', 'bench', 'door',
    'refrigerator', 'sink', 'toilet'
]
PRIORITY_LOW = [
    'bottle', 'tv', 'cell phone', 'laptop', 'book',
    'vase', 'clock', 'potted plant'
]

# Known widths for distance estimation
KNOWN_WIDTH = {
    'person': 0.5,
    'car': 1.8,
    'truck': 2.5,
    'motorcycle': 0.8,
    'bicycle': 0.6,
    'chair': 0.5,
    'dining table': 1.5,
    'couch': 2.0,
    'bench': 1.2,
    'door': 0.9
}

def get_priority(class_name):
    """Enhanced priority determination with more specific categories"""
    if class_name in PRIORITY_HIGH:
        return 3
    elif class_name in PRIORITY_MEDIUM:
        return 2
    return 1

def estimate_distance(bbox_width, actual_width, image_width=640):
    """Estimate distance using object width"""
    try:
        focal_length = 875
        distance = (actual_width * focal_length) / bbox_width
        return round(distance, 1)
    except:
        return None

def get_natural_direction(x_center, y_center, img_width, img_height):
    """Enhanced natural language directions"""
    # Horizontal direction with more granular descriptions
    x_ratio = x_center / img_width
    if x_ratio < 0.3:
        horizontal = "far to your left"
    elif x_ratio < 0.4:
        horizontal = "slightly to your left"
    elif x_ratio < 0.6:
        horizontal = "directly ahead"
    elif x_ratio < 0.7:
        horizontal = "slightly to your right"
    else:
        horizontal = "far to your right"
    
    # Vertical direction with more natural descriptions
    y_ratio = y_center / img_height
    if y_ratio < 0.3:
        vertical = "high up"
    elif y_ratio < 0.4:
        vertical = "above eye level"
    elif y_ratio > 0.7:
        vertical = "near the ground"
    elif y_ratio > 0.6:
        vertical = "low"
    else:
        vertical = "at eye level"
        
    return f"{vertical}, {horizontal}".strip()

def main():
    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    print("Camera initialized successfully!")
    
    # Initialize TTS
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 0.9)
    
    # Initialize voice recognition if available
    voice_enabled = False
    try:
        print("Initializing voice recognition...")
        recognizer = sr.Recognizer()
        
        # List available microphones
        print("\nAvailable microphones:")
        for index, name in enumerate(sr.Microphone.list_microphone_names()):
            print(f"Microphone {index}: {name}")
        
        # Try to use the default microphone
        microphone = sr.Microphone()
        print("\nAdjusting for ambient noise... Please wait...")
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=2)
        
        # Test the microphone with a quick recording
        print("\nTesting microphone with a quick recording...")
        with microphone as source:
            audio = recognizer.listen(source, timeout=1, phrase_time_limit=2)
            print("Audio captured successfully!")
        
        voice_enabled = True
        print("\nVoice commands enabled successfully!")
        print("You can use the following commands:")
        print("1. 'What do you see?'")
        print("2. 'Do you see any [object]?'")
        print("3. 'Are there any [object] nearby?'")
        
        # Initial acknowledgment
        engine.say("Voice commands are ready. You can ask me what I see.")
        engine.runAndWait()
        
    except Exception as e:
        print(f"\nError initializing voice recognition: {str(e)}")
        print("Voice commands will not be available.")
        print("Running in detection-only mode.")
    
    # Timing and state variables
    last_process_time = time.time()
    last_spoken_time = time.time()
    MIN_TIME_BETWEEN_SPEECH = 1.5
    recent_detections = []
    current_detections = []  # New list for current frame detections
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            continue
            
        current_time = time.time()
        
        # Process frame for detections
        if (current_time - last_process_time) >= 0.1:
            results = model(frame, conf=0.45)
            frame_detections = []
            current_detections = []  # Reset current detections
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                    
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = result.names[class_id]
                    
                    priority = get_priority(class_name)
                    current_detections.append(class_name)  # Add to current detections
                    
                    if priority >= 2:  # Only process high and medium priority items
                        x_center = (x1 + x2) / 2
                        y_center = (y1 + y2) / 2
                        bbox_width = x2 - x1
                        
                        direction = get_natural_direction(x_center, y_center, frame.shape[1], frame.shape[0])
                        
                        # Enhanced description with more natural language
                        description = f"{class_name}"
                        if class_name in KNOWN_WIDTH:
                            distance = estimate_distance(bbox_width, KNOWN_WIDTH[class_name], frame.shape[1])
                            if distance:
                                if distance < 1:
                                    description += f" very close, {direction}"
                                else:
                                    description += f" about {distance} meters away, {direction}"
                        else:
                            description += f" {direction}"
                        
                        # Add warning for close objects
                        if priority == 3 and distance and distance < 1:
                            description = f"Warning! {description}"
                        
                        frame_detections.append((priority, confidence, description, (x1, y1, x2, y2)))
            
            # Update recent detections only for automatic announcements
            if frame_detections:
                recent_detections = current_detections
            
            # Announce highest priority detection
            if frame_detections and (current_time - last_spoken_time) >= MIN_TIME_BETWEEN_SPEECH:
                frame_detections.sort(key=lambda x: (x[0], x[1]), reverse=True)
                _, _, description, _ = frame_detections[0]
                print(description)
                try:
                    engine.say(description)
                    engine.runAndWait()
                    last_spoken_time = current_time
                except:
                    pass
            
            # Draw detections
            for _, _, desc, (x1, y1, x2, y2) in frame_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                labelSize, baseLine = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - labelSize[1] - 10),
                            (x1 + labelSize[0], y1),
                            (255, 255, 255), cv2.FILLED)
                cv2.putText(frame, desc, (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            last_process_time = current_time
        
        # Process voice commands if enabled
        if voice_enabled and (current_time - last_spoken_time) >= MIN_TIME_BETWEEN_SPEECH:
            try:
                with microphone as source:
                    print("\nListening for voice command...")
                    audio = recognizer.listen(source, timeout=0.5, phrase_time_limit=3)
                    try:
                        text = recognizer.recognize_google(audio).lower()
                        print(f"\nVoice command detected: {text}")
                        
                        # Acknowledge the command
                        engine.say("I heard you")
                        engine.runAndWait()
                        
                        if "what do you see" in text:
                            if current_detections:  # Use current_detections instead of recent_detections
                                response = f"I can see {', '.join(set(current_detections[:3]))}"
                                print(f"Responding: {response}")
                                engine.say(response)
                                engine.runAndWait()
                                last_spoken_time = current_time
                            else:
                                response = "I don't see anything at the moment"
                                print(f"Responding: {response}")
                                engine.say(response)
                                engine.runAndWait()
                                last_spoken_time = current_time
                        else:
                            for obj_type in PRIORITY_HIGH + PRIORITY_MEDIUM:
                                if f"any {obj_type}" in text or f"see {obj_type}" in text:
                                    response = ""
                                    if obj_type in current_detections:  # Use current_detections
                                        response = f"Yes, I can see a {obj_type}"
                                    else:
                                        response = f"No, I don't see any {obj_type} right now"
                                    print(f"Responding: {response}")
                                    engine.say(response)
                                    engine.runAndWait()
                                    last_spoken_time = current_time
                                    break
                    except sr.UnknownValueError:
                        print("I couldn't understand that command")
                        engine.say("I couldn't understand that command")
                        engine.runAndWait()
                    except sr.RequestError as e:
                        print(f"Could not request results from speech recognition service: {e}")
                        engine.say("I'm having trouble with the speech service")
                        engine.runAndWait()
            except sr.WaitTimeoutError:
                pass
            except Exception as e:
                print(f"Error in voice recognition: {str(e)}")
                engine.say("I encountered an error with voice recognition")
                engine.runAndWait()
        
        cv2.imshow('YOLOv8 Detection', frame)
        if cv2.waitKey(1) >= 0:
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 