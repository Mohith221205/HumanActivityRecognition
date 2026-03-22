#!/usr/bin/env python3
"""Diagnose why pose detection isn't detecting the person"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

print("=" * 70)
print("POSE DETECTION DIAGNOSTIC TOOL")
print("=" * 70)

# Initialize MediaPipe Pose
print("\n1. Initializing MediaPipe Pose...")
try:
    BaseOptions = mp.tasks.BaseOptions
    PoseDetector = mp.tasks.vision.PoseDetector
    PoseDetectorOptions = mp.tasks.vision.PoseDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseDetectorOptions(
        base_options=BaseOptions(model_asset_path="pose_landmarker_full.bundle"),
        running_mode=VisionRunningMode.IMAGE
    )
    detector = PoseDetector.create_from_options(options)
    print("   ✅ MediaPipe Pose loaded successfully")
except Exception as e:
    print(f"   ❌ Failed to load pose detector: {e}")
    print("   Make sure 'pose_landmarker_full.bundle' exists in the current directory")
    exit(1)

# Connect to camera
print("\n2. Connecting to camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("   ❌ Could not open camera")
    exit(1)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("   ✅ Camera connected")

# Test pose detection on live frames
print("\n3. Testing pose detection on 10 frames...")
print("   (Make sure you're visible in the camera)")
print("\n" + "-" * 70)

detect_count = 0
no_detect_count = 0
frame_count = 0

try:
    start_time = time.time()
    while frame_count < 10:
        ret, frame = cap.read()
        if not ret:
            print("   ⚠️  Failed to read frame")
            continue

        frame_count += 1
        h, w, c = frame.shape
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        from mediapipe import Image, ImageFormat
        mp_image = Image(ImageFormat.SRGB, rgb)
        
        # Detect pose
        try:
            results = detector.detect(mp_image)
        except Exception as e:
            print(f"   Frame {frame_count}: ❌ Detection error: {e}")
            continue
        
        # Check results
        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            landmarks = results.pose_landmarks[0]
            detect_count += 1
            visible_count = sum(1 for lm in landmarks if hasattr(lm, 'visibility') and lm.visibility > 0.3)
            print(f"   Frame {frame_count}: ✅ Person detected! ({visible_count} visible keypoints)")
        else:
            no_detect_count += 1
            print(f"   Frame {frame_count}: ❌ No person detected")
            
            # Try to show frame so user can see what camera is capturing
            cv2.imshow("Camera Feed", frame)
            if cv2.waitKey(500) & 0xFF == ord('q'):
                break

except KeyboardInterrupt:
    print("\n   ⏹️  Interrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()

# Summary
print("\n" + "-" * 70)
print(f"\n4. RESULTS SUMMARY:")
print(f"   Frames tested: {frame_count}")
print(f"   Person detected: {detect_count}")
print(f"   Person NOT detected: {no_detect_count}")
print(f"   Detection rate: {(detect_count/frame_count*100):.0f}%" if frame_count > 0 else "")

if detect_count == 0:
    print("\n❌ PROBLEM DIAGNOSIS:")
    print("   • Your pose is NOT being detected at all")
    print("\n   SOLUTIONS TO TRY:")
    print("   1. Check LIGHTING - move to a brighter area")
    print("   2. Check CAMERA - make sure camera lens is clean")
    print("   3. Check DISTANCE - stand 1.5-2 meters from camera")
    print("   4. Check VISIBILITY - make sure your full body is visible")
    print("   5. Check CAMERA ACCESS - verify camera permissions in Windows settings")
    print("\n   ADVANCED TROUBLESHOOTING:")
    print("   • A camera test window should have appeared showing your camera feed")
    print("   • If it's dark/blurry, your lighting/camera is the issue")
    print("   • If it shows nothing, the camera is the issue")
elif detect_count < frame_count / 2:
    print("\n⚠️  WARNING: INCONSISTENT DETECTION")
    print("   • Sometimes detected, sometimes not")
    print("   • This suggests LIGHTING issues or BODY MOVEMENT is too fast")
    print("   • Move slowly and ensure stable, bright lighting")
else:
    print("\n✅ DETECTION WORKING WELL")
    print("   • Your pose is being detected consistently")
    print("   • The activity_detection.py should work now")

print("\n" + "=" * 70)
