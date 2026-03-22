#!/usr/bin/env python3
"""Test if pose detection works with the fixed smoother"""

import cv2
import sys

# Check if imports work
try:
    from activity_detection import (
        create_pose_detector, 
        pose_landmarks_from_frame, 
        KeypointSmoother,
        extract_keypoint_features
    )
    print("✅ All imports successful")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test camera and pose detection
print("\n📷 Testing pose detection on live camera...")
print("   Stand in front of the camera. You should see 'Person detected: YES'")
print("   Press 'q' to quit\n")

try:
    pose_detector = create_pose_detector()
    smoother = KeypointSmoother(smoothing_factor=0.7, confidence_threshold=0.1)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open camera")
        sys.exit(1)
    
    frame_count = 0
    detected_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot read frame")
            break
        
        # Try to extract pose
        features = pose_landmarks_from_frame(frame, pose_detector, smoother)
        frame_count += 1
        
        if features is not None and len(features) == 54:
            detected_count += 1
            text = f"✅ Person detected! ({detected_count}/{frame_count} frames)"
            color = (0, 255, 0)  # Green
        else:
            text = f"❌ No person detected ({detected_count}/{frame_count} frames)"
            color = (0, 0, 255)  # Red
        
        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("Pose Detection Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Summary
    print(f"\n📊 RESULTS:")
    print(f"   Total frames: {frame_count}")
    print(f"   Detected: {detected_count}")
    print(f"   Detection rate: {(detected_count/frame_count*100):.0f}%")
    
    if detected_count == 0:
        print(f"\n❌ No detections at all!")
        print("   • Check lighting (should be bright)")
        print("   • Check camera is not blocked")
        print("   • Try moving closer to camera")
        print("   • Ensure full body is visible")
    elif detected_count < frame_count / 2:
        print(f"\n⚠️  Low detection rate")
        print("   • Try better lighting")
        print("   • Stand still and in center of frame")
    else:
        print(f"\n✅ Detection working well!")
        print("   Ready to run: python activity_detection.py --model activity_model.pkl --camera 0")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
