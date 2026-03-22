#!/usr/bin/env python3
"""Human Activity Recognition using MediaPipe Pose - Simplified Version"""

import argparse, os, pickle, math
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    import mediapipe as mp
    from mediapipe.framework.formats import landmark_pb2
except ImportError as e:
    print(f"ERROR: MediaPipe not installed: {e}")
    exit(1)

# Keypoint mapping
KEYPOINT_INDICES = {
    'nose': 0, 'left_eye': 2, 'right_eye': 5, 
    'left_shoulder': 11, 'right_shoulder': 12,
    'left_elbow': 13, 'right_elbow': 14, 
    'left_wrist': 15, 'right_wrist': 16,
    'left_hip': 23, 'right_hip': 24, 
    'left_knee': 25, 'right_knee': 26, 
    'left_ankle': 27, 'right_ankle': 28
}
KEYPOINT_NAMES = list(KEYPOINT_INDICES.keys())

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def extract_features_from_landmarks(landmarks):
    """Extract 54 features from pose landmarks"""
    try:
        if not landmarks or len(landmarks) < 29:
            return None
        
        # Extract keypoints
        keypoints = {}
        for name, idx in KEYPOINT_INDICES.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                if lm and hasattr(lm, 'x') and hasattr(lm, 'y'):
                    keypoints[name] = (float(lm.x), float(lm.y))
        
        if len(keypoints) < 15:
            return None
        
        # Extract 54 features
        features = []
        
        # 30 features: 15 keypoints * 2 (x, y)
        for name in KEYPOINT_NAMES:
            if name in keypoints:
                features.extend(keypoints[name])
            else:
                features.extend([0.0, 0.0])
        
        # 6 features: vertical distances
        features.extend([
            abs(keypoints['left_hip'][1] - keypoints['left_knee'][1]),
            abs(keypoints['right_hip'][1] - keypoints['right_knee'][1]),
            abs(keypoints['left_knee'][1] - keypoints['left_ankle'][1]),
            abs(keypoints['right_knee'][1] - keypoints['right_ankle'][1]),
            abs(keypoints['left_shoulder'][1] - keypoints['left_hip'][1]),
            abs(keypoints['right_shoulder'][1] - keypoints['right_hip'][1])
        ])
        
        # 8 features: limb lengths
        for j1, j2 in [
            ('left_shoulder', 'left_elbow'),
            ('right_shoulder', 'right_elbow'),
            ('left_elbow', 'left_wrist'),
            ('right_elbow', 'right_wrist'),
            ('left_hip', 'left_knee'),
            ('right_hip', 'right_knee'),
            ('left_knee', 'left_ankle'),
            ('right_knee', 'right_ankle')
        ]:
            if j1 in keypoints and j2 in keypoints:
                features.append(calculate_distance(keypoints[j1], keypoints[j2]))
            else:
                features.append(0.0)
        
        # 2 features: face width and shoulder width
        features.extend([
            calculate_distance(keypoints['left_eye'], keypoints['right_eye']),
            calculate_distance(keypoints['left_shoulder'], keypoints['right_shoulder'])
        ])
        
        # 6 features: body proportions
        hip_y = (keypoints['left_hip'][1] + keypoints['right_hip'][1]) / 2
        shoulder_y = (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) / 2
        ankle_y = (keypoints['left_ankle'][1] + keypoints['right_ankle'][1]) / 2
        
        features.extend([
            abs(shoulder_y - hip_y),
            abs(hip_y - ankle_y),
            hip_y
        ])
        
        # 2 features: knee bends
        left_knee_bend = (calculate_distance(keypoints['left_knee'], keypoints['left_hip']) + 
                         calculate_distance(keypoints['left_knee'], keypoints['left_ankle']))
        right_knee_bend = (calculate_distance(keypoints['right_knee'], keypoints['right_hip']) + 
                          calculate_distance(keypoints['right_knee'], keypoints['right_ankle']))
        hip_ankle_dist_left = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        hip_ankle_dist_right = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        
        features.extend([
            left_knee_bend / (hip_ankle_dist_left + 0.001),
            right_knee_bend / (hip_ankle_dist_right + 0.001)
        ])
        
        # 1 feature: ankle distance
        features.append(calculate_distance(keypoints['left_ankle'], keypoints['right_ankle']))
        
        # 1 feature: arm asymmetry
        left_arm_dist = calculate_distance(keypoints['left_shoulder'], keypoints['left_wrist'])
        right_arm_dist = calculate_distance(keypoints['right_shoulder'], keypoints['right_wrist'])
        features.append(abs(left_arm_dist - right_arm_dist) / (left_arm_dist + right_arm_dist + 0.001))
        
        # 1 feature: leg asymmetry
        left_leg_dist = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        right_leg_dist = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        features.append(abs(left_leg_dist - right_leg_dist) / (left_leg_dist + right_leg_dist + 0.001))
        
        return features if len(features) == 54 else None
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def detect_pose(frame, pose):
    """Detect pose landmarks in frame"""
    try:
        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process
        results = pose.process(rgb)
        
        if not results.pose_landmarks:
            return None, None
        
        return results.pose_landmarks.landmark, results
    except Exception as e:
        print(f"Error detecting pose: {e}")
        return None, None

def draw_landmarks(frame, landmarks, connections):
    """Draw pose landmarks on frame"""
    try:
        # Create landmark list for drawing
        pose_landmarks = landmark_pb2.NormalizedLandmarkList()
        for landmark in landmarks:
            lm = pose_landmarks.landmark.add()
            lm.x = landmark.x
            lm.y = landmark.y
            lm.z = landmark.z
            if hasattr(landmark, 'visibility'):
                lm.visibility = landmark.visibility
        
        # Draw
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing.draw_landmarks(
            frame,
            pose_landmarks,
            connections,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
        )
    except Exception as e:
        print(f"Error drawing landmarks: {e}")

def load_model(model_path):
    """Load trained model"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    with open(model_path, "rb") as f:
        checkpoint = pickle.load(f)
    
    if "model" not in checkpoint or "label_encoder" not in checkpoint:
        raise ValueError("Invalid model format")
    
    return checkpoint

def run_live_inference(model_path, camera_index=0):
    """Run live activity recognition"""
    print("Loading model...")
    checkpoint = load_model(model_path)
    model = checkpoint["model"]
    encoder = checkpoint["label_encoder"]
    
    print("Initializing MediaPipe Pose...")
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    )
    
    mp_pose = mp.solutions.pose
    
    print("Opening camera...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Starting activity recognition. Press ESC to exit.")
    print("=" * 60)
    
    frame_count = 0
    detected_count = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect pose
            landmarks, results = detect_pose(frame, pose)
            
            predicted_label = "Searching..."
            confidence = 0.0
            text_color = (0, 255, 255)  # Yellow = searching
            
            if landmarks:
                detected_count += 1
                
                # Draw landmarks
                try:
                    draw_landmarks(frame, landmarks, mp_pose.POSE_CONNECTIONS)
                except:
                    pass
                
                # Extract features and predict
                features = extract_features_from_landmarks(landmarks)
                
                if features and len(features) == 54:
                    X = np.array(features).reshape(1, -1)
                    pred_idx = model.predict(X)[0]
                    predicted_label = encoder.inverse_transform([pred_idx])[0]
                    confidence = max(model.predict_proba(X)[0])
                    text_color = (0, 255, 0)  # Green = detected
                    
                    # Print detection every 30 frames
                    if frame_count % 30 == 0:
                        print(f"Frame {frame_count}: {predicted_label} ({confidence:.2%})")
                else:
                    predicted_label = "Invalid features"
                    text_color = (0, 165, 255)  # Orange = invalid
            
            # Display text
            cv2.putText(frame, f"Activity: {predicted_label} ({confidence:.2f})", 
                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
            cv2.putText(frame, f"Press ESC to exit", 
                       (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("Activity Recognition", frame)
            
            # Check for ESC key
            if cv2.waitKey(1) & 0xFF == 27:
                break
    
    finally:
        print("=" * 60)
        print(f"Session summary:")
        print(f"  Total frames: {frame_count}")
        print(f"  Frames with detection: {detected_count}")
        if frame_count > 0:
            print(f"  Detection rate: {(detected_count/frame_count*100):.1f}%")
        
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human Activity Recognition")
    parser.add_argument("--model", type=str, default="activity_model.pkl", 
                      help="Path to trained model")
    parser.add_argument("--camera", type=int, default=0, 
                      help="Camera index (default: 0)")
    
    args = parser.parse_args()
    
    try:
        run_live_inference(args.model, args.camera)
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
