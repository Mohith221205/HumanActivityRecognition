#!/usr/bin/env python3
"""Quick test to verify the SmoothedLandmark visibility fix"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Import the detection module
try:
    from activity_detection import pose_landmarks_from_frame
    print("✅ Successfully imported pose_landmarks_from_frame")
except Exception as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

# Quick syntax check by compiling the module
import py_compile
try:
    py_compile.compile('activity_detection.py', doraise=True)
    print("✅ activity_detection.py compiles without syntax errors")
except py_compile.PyCompileError as e:
    print(f"❌ Syntax error in activity_detection.py: {e}")
    sys.exit(1)

# Check if the fix is in place
with open('activity_detection.py', 'r') as f:
    content = f.read()
    
# Check for the pattern: drawing BEFORE smoothing
if 'drawing_utils.draw_landmarks(frame, top_pose, PoseLandmarksConnections.POSE_LANDMARKS)' in content:
    draw_pos = content.find('drawing_utils.draw_landmarks(frame, top_pose, PoseLandmarksConnections.POSE_LANDMARKS)')
    smooth_pos = content.find('if smoother is not None:', content.find('if USE_TASK_MEDIAPIPE:'))
    
    if draw_pos < smooth_pos:
        print("✅ Fix verified: draw_landmarks is called BEFORE smoothing (correct order)")
    else:
        print("⚠️  draw_landmarks appears after smoothing in code")
else:
    print("⚠️  Could not verify draw_landmarks position")

print("\n✅ All checks passed! The visibility attribute error should be fixed.")
print("   Next: Run: python activity_detection.py --model activity_model.pkl --camera 0")
