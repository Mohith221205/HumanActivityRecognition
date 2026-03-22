#!/usr/bin/env python3
"""Quick test of pose detection"""
import cv2
import mediapipe as mp
import os
from pathlib import Path

print("Testing pose detection with your camera...")
print("=" * 60)

# Check if we have OLD or NEW MediaPipe
has_old = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
print(f"MediaPipe version: {'OLD API (solutions)' if has_old else 'NEW API (tasks)'}")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open camera 0")
    exit(1)

print("Camera opened successfully!")
print("=" * 60)

if has_old:
    print("Using OLD MediaPipe API")
    pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.3, min_tracking_confidence=0.3)
    mp_draw = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose
    
    frame_count = 0
    detected_count = 0
    print("Running detection test... (testing for 5 seconds)")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        
        frame_count += 1
        
        if results.pose_landmarks:
            detected_count += 1
            mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            cv2.putText(frame, "POSE DETECTED ✓", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Searching for pose...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        cv2.putText(frame, f"Frames: {frame_count} | Detected: {detected_count}", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Pose Detection Test", frame)
        
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break
        
        if frame_count >= 150:  # ~5 seconds at 30fps
            break
    
    print(f"Test completed:")
    print(f"  Total frames: {frame_count}")
    print(f"  Frames with pose: {detected_count}")
    print(f"  Detection rate: {(detected_count/frame_count*100):.1f}%")
    
    if detected_count == 0:
        print("\n⚠ No poses detected. Try:")
        print("  1. Get closer to the camera")
        print("  2. Ensure better lighting")
        print("  3. Face the camera directly")
    elif detected_count < frame_count * 0.5:
        print("\n⚠ Low detection rate. Try better lighting and positioning")
    else:
        print("\n✓ Good detection rate! Live inference should work well.")
else:
    print("Using NEW MediaPipe Task API - not tested in this script")

cap.release()
cv2.destroyAllWindows()
print("Test completed. Press ESC in window to close or wait...")
