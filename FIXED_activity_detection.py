#!/usr/bin/env python3
"""
Human Activity Recognition using MediaPipe Pose
Detects: Standing, Walking, Sitting
Uses 15 keypoints and extracts 54 features for classification
"""

import argparse
import os
import pickle
import threading
import math
import csv
from datetime import datetime

import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder

# MediaPipe imports
try:
    import mediapipe as mp
    USE_OLD_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
except Exception:
    mp = None
    USE_OLD_MEDIAPIPE = False

if not USE_OLD_MEDIAPIPE:
    from mediapipe.tasks.python.vision import RunningMode
    from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.pose_landmarker import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        PoseLandmarksConnections,
    )
    from mediapipe.tasks.python.vision import drawing_utils

TASK_MODEL_DIR = "models"
TASK_MODEL_NAME = "pose_landmarker_lite.task"
TASK_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

# MediaPipe Pose Landmarker indices for the 15 keypoints we need
KEYPOINT_INDICES = {
    'nose': 0,
    'left_eye': 2,
    'right_eye': 5,
    'left_shoulder': 11,
    'right_shoulder': 12,
    'left_elbow': 13,
    'right_elbow': 14,
    'left_wrist': 15,
    'right_wrist': 16,
    'left_hip': 23,
    'right_hip': 24,
    'left_knee': 25,
    'right_knee': 26,
    'left_ankle': 27,
    'right_ankle': 28,
}

KEYPOINT_NAMES = list(KEYPOINT_INDICES.keys())


def ensure_pose_model(model_path):
    """Download pose landmarker model if not present"""
    import urllib.request
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if not os.path.exists(model_path):
        print(f"Downloading pose model to {model_path}...")
        urllib.request.urlretrieve(TASK_MODEL_URL, model_path)
        print("Download completed.")


def create_pose_detector():
    """Create and return a pose detector instance"""
    if USE_OLD_MEDIAPIPE:
        mp_pose = mp.solutions.pose
        return mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    model_path = os.path.join(TASK_MODEL_DIR, TASK_MODEL_NAME)
    ensure_pose_model(model_path)
    base_options = BaseOptions(model_asset_path=model_path)
    options = PoseLandmarkerOptions(base_options=base_options, running_mode=RunningMode.IMAGE)
    return PoseLandmarker.create_from_options(options)


def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points (x, y)"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


class KeypointSmoother:
    """
    Smooth keypoint jitter using exponential moving average (EMA) filter.
    Reduces vibrations and noise in pose detection.
    """
    def __init__(self, smoothing_factor=0.7, confidence_threshold=0.1):
        self.smoothing_factor = smoothing_factor  # 0.7 = 70% new frame, 30% history
        self.confidence_threshold = confidence_threshold
        self.smoothed_keypoints = None
    
    def smooth(self, landmarks, indices):
        """
        Apply EMA smoothing to keypoints.
        Accept any landmarks that are present (no visibility filtering).
        Returns smoothed landmark list.
        """
        if landmarks is None:
            return None
        
        try:
            # Initialize smoothed keypoints on first frame
            if self.smoothed_keypoints is None:
                self.smoothed_keypoints = list(landmarks)
                return landmarks
            
            # Apply EMA smoothing to all available landmarks
            smoothed_list = []
            
            for idx in range(len(landmarks)):
                current_lm = landmarks[idx]
                prev_lm = self.smoothed_keypoints[idx] if idx < len(self.smoothed_keypoints) else current_lm
                
                # Only smooth if we have x, y coordinates
                if not hasattr(current_lm, 'x') or not hasattr(current_lm, 'y'):
                    smoothed_list.append(current_lm)
                    continue
                
                # EMA: new_value = alpha * current + (1 - alpha) * previous
                smoothed_x = (self.smoothing_factor * current_lm.x + 
                             (1 - self.smoothing_factor) * prev_lm.x)
                smoothed_y = (self.smoothing_factor * current_lm.y + 
                             (1 - self.smoothing_factor) * prev_lm.y)
                
                # Create smoothed landmark preserving all original attributes
                class SmoothedLandmark:
                    pass
                
                smooth_lm = SmoothedLandmark()
                smooth_lm.x = smoothed_x
                smooth_lm.y = smoothed_y
                
                # Preserve other attributes like presence, visibility, z, etc.
                for attr in ['presence', 'visibility', 'z']:
                    if hasattr(current_lm, attr):
                        setattr(smooth_lm, attr, getattr(current_lm, attr))
                
                smoothed_list.append(smooth_lm)
            
            self.smoothed_keypoints = smoothed_list
            return smoothed_list
            
        except Exception as e:
            # If smoothing fails, just return original landmarks
            return landmarks
    
    def reset(self):
        """Reset smoother state (useful when switching activities)."""
        self.smoothed_keypoints = None


def extract_keypoint_features(landmarks):
    """
    Extract 54 features from 15 keypoints for activity classification.
    """
    try:
        if not landmarks or len(landmarks) < 29:
            return None
        
        keypoints = {}
        for name, idx in KEYPOINT_INDICES.items():
            if idx < len(landmarks):
                try:
                    lm = landmarks[idx]
                    keypoints[name] = (float(lm.x), float(lm.y))
                except (AttributeError, TypeError, IndexError, ValueError):
                    pass
        
        if len(keypoints) < 15:
            return None
        
        features = []
        
        # 1. Add x, y coordinates for each keypoint (30 features)
        for name in KEYPOINT_NAMES:
            x, y = keypoints[name]
            features.append(x)
            features.append(y)
        
        # 2. Add relative height features (6 features)
        features.append(abs(keypoints['left_hip'][1] - keypoints['left_knee'][1]))
        features.append(abs(keypoints['right_hip'][1] - keypoints['right_knee'][1]))
        features.append(abs(keypoints['left_knee'][1] - keypoints['left_ankle'][1]))
        features.append(abs(keypoints['right_knee'][1] - keypoints['right_ankle'][1]))
        features.append(abs(keypoints['left_shoulder'][1] - keypoints['left_hip'][1]))
        features.append(abs(keypoints['right_shoulder'][1] - keypoints['right_hip'][1]))
        
        # 3. Add distance features (8 features)
        features.append(calculate_distance(keypoints['left_shoulder'], keypoints['left_elbow']))
        features.append(calculate_distance(keypoints['right_shoulder'], keypoints['right_elbow']))
        features.append(calculate_distance(keypoints['left_elbow'], keypoints['left_wrist']))
        features.append(calculate_distance(keypoints['right_elbow'], keypoints['right_wrist']))
        features.append(calculate_distance(keypoints['left_hip'], keypoints['left_knee']))
        features.append(calculate_distance(keypoints['right_hip'], keypoints['right_knee']))
        features.append(calculate_distance(keypoints['left_knee'], keypoints['left_ankle']))
        features.append(calculate_distance(keypoints['right_knee'], keypoints['right_ankle']))
        
        # 4. Add width features (2 features)
        features.append(calculate_distance(keypoints['left_eye'], keypoints['right_eye']))
        features.append(calculate_distance(keypoints['left_shoulder'], keypoints['right_shoulder']))
        
        # 5. Body posture features (3 features)
        hip_y = (keypoints['left_hip'][1] + keypoints['right_hip'][1]) / 2
        shoulder_y = (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) / 2
        ankle_y = (keypoints['left_ankle'][1] + keypoints['right_ankle'][1]) / 2
        
        features.append(abs(shoulder_y - hip_y))
        features.append(abs(hip_y - ankle_y))
        features.append(hip_y)
        
        # 6. Knee bend angles (2 features)
        left_knee_bend = calculate_distance(keypoints['left_knee'], keypoints['left_hip']) + calculate_distance(keypoints['left_knee'], keypoints['left_ankle'])
        right_knee_bend = calculate_distance(keypoints['right_knee'], keypoints['right_hip']) + calculate_distance(keypoints['right_knee'], keypoints['right_ankle'])
        hip_ankle_dist_left = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        hip_ankle_dist_right = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        
        features.append(left_knee_bend / (hip_ankle_dist_left + 0.001))
        features.append(right_knee_bend / (hip_ankle_dist_right + 0.001))
        
        # 7. Leg spread (1 feature)
        leg_spread = calculate_distance(keypoints['left_ankle'], keypoints['right_ankle'])
        features.append(leg_spread)
        
        # 8. Body symmetry (2 features)
        left_arm_dist = calculate_distance(keypoints['left_shoulder'], keypoints['left_wrist'])
        right_arm_dist = calculate_distance(keypoints['right_shoulder'], keypoints['right_wrist'])
        arm_asymmetry = abs(left_arm_dist - right_arm_dist) / (left_arm_dist + right_arm_dist + 0.001)
        features.append(arm_asymmetry)
        
        left_leg_dist = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        right_leg_dist = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        leg_asymmetry = abs(left_leg_dist - right_leg_dist) / (left_leg_dist + right_leg_dist + 0.001)
        features.append(leg_asymmetry)
        
        return features
    
    except Exception as e:
        return None


def pose_landmarks_from_frame(frame, pose_detector, smoother=None):
    """Extract pose landmarks with optional smoothing"""
    try:
        if USE_OLD_MEDIAPIPE:
            mp_pose = mp.solutions.pose
            mp_draw = mp.solutions.drawing_utils
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.process(rgb)
            if not results.pose_landmarks:
                return None
            
            # Draw with original landmarks  
            mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            # Apply smoothing only for feature extraction
            landmarks = results.pose_landmarks.landmark
            if smoother is not None:
                landmarks = smoother.smooth(landmarks, list(KEYPOINT_INDICES.values()))
            
            features = extract_keypoint_features(landmarks)
            return features

        if USE_TASK_MEDIAPIPE:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = Image(ImageFormat.SRGB, rgb)
            results = pose_detector.detect(mp_image)
            
            if not results.pose_landmarks or len(results.pose_landmarks) == 0:
                return None
            
            # Draw with original landmarks
            top_pose = results.pose_landmarks[0]
            try:
                drawing_utils.draw_landmarks(frame, top_pose, PoseLandmarksConnections.POSE_LANDMARKS)
            except:
                pass
            
            # Apply smoothing only for feature extraction
            if smoother is not None:
                top_pose = smoother.smooth(top_pose, list(KEYPOINT_INDICES.values()))
            
            features = extract_keypoint_features(top_pose)
            return features

    except Exception as e:
        return None
    
    return None


def load_model(model_path):
    """Load a trained model"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, "rb") as f:
        checkpoint = pickle.load(f)

    if "model" not in checkpoint or "label_encoder" not in checkpoint or "feature_size" not in checkpoint:
        raise ValueError("Invalid model file format")

    return checkpoint


def run_live_inference(model_path, camera_index, stop_event=None, status_callback=None):
    """Run live activity detection"""
    checkpoint = load_model(model_path)
    model = checkpoint["model"]
    encoder = checkpoint["label_encoder"]
    expected_feature_count = checkpoint["feature_size"]
    
    print(f"Model expects {expected_feature_count} features. Using 54 features (15 keypoints + posture + angle + symmetry).")

    pose_detector = create_pose_detector()
    smoother = KeypointSmoother(smoothing_factor=0.7, confidence_threshold=0.1)
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    if status_callback is not None:
        status_callback("Running")

    print("Starting activity recognition. Press ESC to exit.")

    try:
        while cap.isOpened() and (stop_event is None or not stop_event.is_set()):
            ret, frame = cap.read()
            if not ret:
                break

            features = pose_landmarks_from_frame(frame, pose_detector, smoother)
            predicted_label = "No person detected"
            confidence = 0.0

            if features is not None and len(features) == 54:
                X = np.array(features).reshape(1, -1)
                pred_index = model.predict(X)[0]
                predicted_label = encoder.inverse_transform([pred_index])[0]
                proba = model.predict_proba(X)[0]
                confidence = max(proba)
            elif features is not None:
                predicted_label = f"Invalid landmarks ({len(features)} features)"

            cv2.putText(frame, f"Activity: {predicted_label} ({confidence:.2f})", (10, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Activity Recognition", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(pose_detector, "close"):
            pose_detector.close()

        if status_callback is not None:
            status_callback("Stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human Activity Recognition")
    parser.add_argument("--model", type=str, default="activity_model.pkl", help="Path to model file")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    
    args = parser.parse_args()
    run_live_inference(args.model, args.camera)
