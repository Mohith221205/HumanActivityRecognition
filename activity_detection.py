#!/usr/bin/env python3
"""Human Activity Recognition using MediaPipe Pose (Task-based API)"""

import argparse
import os
import pickle
import math
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder

from mediapipe.tasks.python.vision import RunningMode, PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

# Pose model paths
TASK_MODEL_DIR = "models"
TASK_MODEL_NAME = "pose_landmarker_lite.task"
TASK_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
WALKING_TO_STANDING_THRESHOLD = 0.65

def ensure_pose_model():
    """Ensure pose model is downloaded"""
    model_path = os.path.join(TASK_MODEL_DIR, TASK_MODEL_NAME)
    os.makedirs(TASK_MODEL_DIR, exist_ok=True)
    
    if not os.path.exists(model_path):
        print(f"   Downloading pose model...")
        try:
            import urllib.request
            urllib.request.urlretrieve(TASK_MODEL_URL, model_path)
            print(f"   [OK] Model downloaded")
        except Exception as e:
            print(f"   [ERROR] Error: {e}")
            raise
    return model_path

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

class MotionTracker:
    """Track motion/velocity across frames to distinguish standing from walking"""
    def __init__(self, buffer_size=5):
        self.buffer_size = buffer_size
        self.hip_positions = []  # Store last N hip positions
        
    def add_position(self, hip_x, hip_y):
        """Add current hip position to tracking"""
        self.hip_positions.append((hip_x, hip_y))
        # Keep only last buffer_size positions
        if len(self.hip_positions) > self.buffer_size:
            self.hip_positions.pop(0)
    
    def get_velocity(self):
        """Calculate velocity (distance moved per frame)"""
        if len(self.hip_positions) < 2:
            return 0.0
        
        # Calculate average distance between consecutive frames
        distances = []
        for i in range(len(self.hip_positions) - 1):
            p1 = self.hip_positions[i]
            p2 = self.hip_positions[i + 1]
            dist = calculate_distance(p1, p2)
            distances.append(dist)
        
        return np.mean(distances) if distances else 0.0
    
    def get_total_movement(self):
        """Calculate total distance moved"""
        if len(self.hip_positions) < 2:
            return 0.0
        return calculate_distance(self.hip_positions[0], self.hip_positions[-1])
    
    def get_movement_variance(self):
        """Calculate how consistent the movement is (walking vs jittering)"""
        if len(self.hip_positions) < 3:
            return 0.0
        
        distances = []
        for i in range(len(self.hip_positions) - 1):
            p1 = self.hip_positions[i]
            p2 = self.hip_positions[i + 1]
            dist = calculate_distance(p1, p2)
            distances.append(dist)
        
        if not distances:
            return 0.0
        mean_dist = np.mean(distances)
        variance = np.var(distances)
        return variance / (mean_dist + 0.001)  # Normalized variance

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def extract_features_from_landmarks(landmarks, velocity=0.0, movement_var=0.0):
    """Extract 58 features from pose landmarks + motion
    
    Original 54 features from pose + 4 new motion features = 58 total
    """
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
        
        # Extract 54 features (same as before)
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
        
        # NEW: 4 MOTION FEATURES
        # These help distinguish standing (low velocity) from walking (high velocity)
        features.extend([
            velocity,              # Frame-to-frame movement speed
            movement_var,          # Consistency of movement
            velocity ** 2,         # Squared velocity (emphasize walking)
            max(0, velocity - 0.02)  # Movement above resting threshold
        ])
        
        return features if len(features) == 58 else None
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def draw_landmarks_on_image(rgb_image, pose_landmarks):
    """Draw pose landmarks on image"""
    try:
        # Get image dimensions
        h, w, c = rgb_image.shape
        
        # Draw connections (skeleton)
        connections = [
            (11, 12),  # shoulders
            (11, 13), (13, 15),  # left arm
            (12, 14), (14, 16),  # right arm
            (11, 23), (12, 24),  # body to hips
            (23, 24),  # hips
            (23, 25), (25, 27),  # left leg
            (24, 26), (26, 28),  # right leg
            (0, 1), (0, 2), (1, 2),  # head
            (0, 4), (0, 3),  # eyes to nose
        ]
        
        for connection in connections:
            start_idx, end_idx = connection
            if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                start_lm = pose_landmarks[start_idx]
                end_lm = pose_landmarks[end_idx]
                
                start_pos = (int(start_lm.x * w), int(start_lm.y * h))
                end_pos = (int(end_lm.x * w), int(end_lm.y * h))
                
                cv2.line(rgb_image, start_pos, end_pos, (0, 255, 0), 2)
        
        # Draw landmarks (circles)
        for landmark in pose_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(rgb_image, (x, y), 4, (0, 255, 0), -1)
        
        return rgb_image
    except Exception as e:
        print(f"Error drawing landmarks: {e}")
        return rgb_image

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
    """Run live activity recognition using MediaPipe Task API"""
    print("=" * 70)
    print("HUMAN ACTIVITY RECOGNITION - LIVE INFERENCE")
    print("=" * 70)
    
    print("\n1. Loading model...")
    checkpoint = load_model(model_path)
    model = checkpoint["model"]
    encoder = checkpoint["label_encoder"]
    class_labels = list(encoder.classes_)
    walking_label = next((label for label in class_labels if str(label).strip().lower() == "walking"), None)
    standing_label = next((label for label in class_labels if str(label).strip().lower() == "standing"), None)
    standing_idx = class_labels.index(standing_label) if standing_label is not None else None

    print(f"   [OK] Model loaded with classes: {class_labels}")
    if walking_label is not None and standing_label is not None:
        print(f"   [OK] Walking override enabled: walking < {WALKING_TO_STANDING_THRESHOLD:.2f} -> {standing_label}")
    else:
        print("   [INFO] Walking override disabled (walking/standing class not found in model)")
    
    print("\n2. Setting up pose detector...")
    # Ensure model is downloaded
    task_model_path = ensure_pose_model()
    
    # Create pose landmarker options
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=task_model_path),
        running_mode=RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3
    )
    detector = PoseLandmarker.create_from_options(options)
    print("   [OK] Pose detector initialized")
    
    print("\n3. Opening camera...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")
    
    # Set resolution for faster processing
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print(f"   [OK] Camera opened (index: {camera_index})")
    
    print("\n" + "=" * 70)
    print("Starting activity recognition - Press ESC to exit")
    print("=" * 70 + "\n")
    
    frame_count = 0
    detected_count = 0
    motion_tracker = MotionTracker(buffer_size=5)  # Track last 5 frames for velocity
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Create MediaPipe Image
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            
            # Detect pose using Task API
            detection_result = detector.detect(mp_image)
            
            predicted_label = "Searching..."
            confidence = 0.0
            text_color = (0, 255, 255)  # Yellow = searching
            
            if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                detected_count += 1
                landmarks = detection_result.pose_landmarks[0]
                
                # Draw landmarks on frame
                frame = draw_landmarks_on_image(frame, landmarks)
                
                # Track hip movement for velocity calculation
                # Hip position: average of left and right hips
                left_hip = landmarks[23]  # left hip
                right_hip = landmarks[24]  # right hip
                hip_x = (left_hip.x + right_hip.x) / 2
                hip_y = (left_hip.y + right_hip.y) / 2
                motion_tracker.add_position(hip_x, hip_y)
                
                # Get velocity and movement metrics
                velocity = motion_tracker.get_velocity()
                movement_var = motion_tracker.get_movement_variance()
                
                # Extract features with motion information
                features = extract_features_from_landmarks(landmarks, velocity, movement_var)
                
                if features and len(features) == 58:
                    X = np.array(features).reshape(1, -1)
                    probabilities = model.predict_proba(X)[0]
                    pred_idx = int(np.argmax(probabilities))
                    predicted_label = class_labels[pred_idx]
                    confidence = float(probabilities[pred_idx])

                    # Force low-confidence walking predictions to standing to reduce jitter.
                    if (
                        walking_label is not None
                        and standing_idx is not None
                        and str(predicted_label).strip().lower() == "walking"
                        and confidence < WALKING_TO_STANDING_THRESHOLD
                    ):
                        predicted_label = standing_label
                        confidence = float(probabilities[standing_idx])

                    text_color = (0, 255, 0)  # Green = detected
                    
                    # Print detection every 30 frames (~1 second at 30fps)
                    if frame_count % 30 == 0:
                        print(f"Frame {frame_count}: {predicted_label} ({confidence:.2%}) | Velocity: {velocity:.4f}")
                else:
                    predicted_label = "Invalid features"
                    text_color = (0, 165, 255)  # Orange = invalid
            
            # Display activity label
            cv2.putText(frame, f"Activity: {predicted_label} ({confidence:.2f})", 
                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
            cv2.putText(frame, "Press ESC to exit", 
                       (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("Activity Recognition", frame)
            
            # Check for ESC key
            if cv2.waitKey(1) & 0xFF == 27:
                break
    
    finally:
        print("\n" + "=" * 70)
        print("SESSION COMPLETE")
        print("=" * 70)
        print(f"Total frames processed: {frame_count}")
        print(f"Frames with pose detected: {detected_count}")
        if frame_count > 0:
            print(f"Detection rate: {(detected_count/frame_count*100):.1f}%")
        print("=" * 70)
        
        cap.release()
        cv2.destroyAllWindows()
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
        print(f"\n[ERROR]: {e}")
        import traceback
        traceback.print_exc()
