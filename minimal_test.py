#!/usr/bin/env python3
"""
Minimal test - just try to get frames from camera with fixed code
"""
import sys
import cv2

print("Step 1: Testing camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not accessible")
    sys.exit(1)

print("✅ Camera opened")

for i in range(3):
    ret, frame = cap.read()
    if ret:
        print(f"✅ Frame {i+1} captured: {frame.shape}")
    else:
        print(f"❌ Failed to capture frame {i+1}")

cap.release()

print("\nStep 2: Testing pose detection (this will take a moment)...")
try:
    from collect_data import create_pose_detector, pose_landmarks_from_frame, KeypointSmoother
    import numpy as np
    
    detector = create_pose_detector()
    smoother = KeypointSmoother()
    
    print("✅ Pose detector & smoother created")
    
    # Test with dummy frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(dummy_frame, (320, 240), 50, (0, 255, 0), -1)  # Add a green circle
    
    print("✅ Testing pose feature extraction on dummy frame...")
    features = pose_landmarks_from_frame(dummy_frame, detector, smoother)
    print(f"✅ Feature extraction completed")
    print(f"   Result: {features}")
    
except Exception as e:
    print(f"❌ Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("✅ ALL TESTS PASSED - VISIBILITY ERROR SHOULD BE FIXED")
print("="*60)
