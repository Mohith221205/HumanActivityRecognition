#!/usr/bin/env python3
import cv2
print("Testing camera and pose detection...")

# Test 1: Camera
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ret, frame = cap.read()
    cap.release()
    if ret:
        print("✅ Camera works, resolution:", frame.shape)
    else:
        print("❌ Camera opened but can't read frames")
else:
    print("❌ Camera not accessible")

# Test 2: Import activity_detection modules
try:
    from activity_detection import create_pose_detector, pose_landmarks_from_frame
    import numpy as np
    
    # Create detector
    detector = create_pose_detector()
    print("✅ Pose detector created")
    
    # Try one frame
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # Try to detect
            from activity_detection import KeypointSmoother
            smoother = KeypointSmoother()
            features = pose_landmarks_from_frame(frame, detector, smoother)
            
            if features is not None:
                print(f"✅ Pose detected! Features: {len(features)}")
            else:
                print("❌ Pose not detected on camera frame")
        else:
            print("❌ Could not read camera frame")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
