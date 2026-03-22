#!/usr/bin/env python3
"""Human Activity Recognition using MediaPipe Pose"""

import argparse, os, pickle, threading, math, urllib.request
import cv2, numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    import mediapipe as mp
    USE_OLD_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
except:
    USE_OLD_MEDIAPIPE = False

if not USE_OLD_MEDIAPIPE:
    from mediapipe.tasks.python.vision import RunningMode
    from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarker, PoseLandmarkerOptions, PoseLandmarksConnections
    from mediapipe.tasks.python.vision import drawing_utils

TASK_MODEL_DIR = "models"
TASK_MODEL_NAME = "pose_landmarker_lite.task"
TASK_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

KEYPOINT_INDICES = {'nose': 0, 'left_eye': 2, 'right_eye': 5, 'left_shoulder': 11, 'right_shoulder': 12,
                    'left_elbow': 13, 'right_elbow': 14, 'left_wrist': 15, 'right_wrist': 16,
                    'left_hip': 23, 'right_hip': 24, 'left_knee': 25, 'right_knee': 26, 'left_ankle': 27, 'right_ankle': 28}
KEYPOINT_NAMES = list(KEYPOINT_INDICES.keys())

def ensure_pose_model(model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if not os.path.exists(model_path):
        print(f"Downloading pose model...")
        urllib.request.urlretrieve(TASK_MODEL_URL, model_path)

def create_pose_detector():
    if USE_OLD_MEDIAPIPE:
        return mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.3, min_tracking_confidence=0.3)
    model_path = os.path.join(TASK_MODEL_DIR, TASK_MODEL_NAME)
    ensure_pose_model(model_path)
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path), running_mode=RunningMode.IMAGE)
    return PoseLandmarker.create_from_options(options)

def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

class KeypointSmoother:
    def __init__(self, smoothing_factor=0.7, confidence_threshold=0.1):
        self.smoothing_factor = smoothing_factor
        self.smoothed_keypoints = None
    
    def smooth(self, landmarks, indices):
        if landmarks is None:
            return None
        if self.smoothed_keypoints is None:
            self.smoothed_keypoints = list(landmarks)
            return landmarks
        smoothed_list = []
        for idx in range(len(landmarks)):
            current_lm = landmarks[idx]
            prev_lm = self.smoothed_keypoints[idx] if idx < len(self.smoothed_keypoints) else current_lm
            if not hasattr(current_lm, 'x') or not hasattr(current_lm, 'y'):
                smoothed_list.append(current_lm)
                continue
            smoothed_x = self.smoothing_factor * current_lm.x + (1 - self.smoothing_factor) * prev_lm.x
            smoothed_y = self.smoothing_factor * current_lm.y + (1 - self.smoothing_factor) * prev_lm.y
            class SmoothedLandmark: pass
            smooth_lm = SmoothedLandmark()
            smooth_lm.x, smooth_lm.y = smoothed_x, smoothed_y
            for attr in ['presence', 'visibility', 'z']:
                if hasattr(current_lm, attr):
                    setattr(smooth_lm, attr, getattr(current_lm, attr))
            smoothed_list.append(smooth_lm)
        self.smoothed_keypoints = smoothed_list
        return smoothed_list
    
    def reset(self):
        self.smoothed_keypoints = None

def extract_keypoint_features(landmarks):
    try:
        if not landmarks or len(landmarks) < 29:
            return None
        keypoints = {}
        for name, idx in KEYPOINT_INDICES.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                if lm:
                    keypoints[name] = (float(lm.x), float(lm.y))
        if len(keypoints) < 15:
            return None
        features = [keypoints[name][i] for name in KEYPOINT_NAMES for i in range(2)]
        features.extend([abs(keypoints['left_hip'][1] - keypoints['left_knee'][1]),
                        abs(keypoints['right_hip'][1] - keypoints['right_knee'][1]),
                        abs(keypoints['left_knee'][1] - keypoints['left_ankle'][1]),
                        abs(keypoints['right_knee'][1] - keypoints['right_ankle'][1]),
                        abs(keypoints['left_shoulder'][1] - keypoints['left_hip'][1]),
                        abs(keypoints['right_shoulder'][1] - keypoints['right_hip'][1])])
        for j1, j2 in [('left_shoulder', 'left_elbow'), ('right_shoulder', 'right_elbow'), 
                       ('left_elbow', 'left_wrist'), ('right_elbow', 'right_wrist'),
                       ('left_hip', 'left_knee'), ('right_hip', 'right_knee'),
                       ('left_knee', 'left_ankle'), ('right_knee', 'right_ankle')]:
            features.append(calculate_distance(keypoints[j1], keypoints[j2]))
        features.extend([calculate_distance(keypoints['left_eye'], keypoints['right_eye']),
                        calculate_distance(keypoints['left_shoulder'], keypoints['right_shoulder'])])
        hip_y = (keypoints['left_hip'][1] + keypoints['right_hip'][1]) / 2
        shoulder_y = (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) / 2
        ankle_y = (keypoints['left_ankle'][1] + keypoints['right_ankle'][1]) / 2
        features.extend([abs(shoulder_y - hip_y), abs(hip_y - ankle_y), hip_y])
        left_knee_bend = calculate_distance(keypoints['left_knee'], keypoints['left_hip']) + calculate_distance(keypoints['left_knee'], keypoints['left_ankle'])
        right_knee_bend = calculate_distance(keypoints['right_knee'], keypoints['right_hip']) + calculate_distance(keypoints['right_knee'], keypoints['right_ankle'])
        hip_ankle_dist_left = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        hip_ankle_dist_right = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        features.extend([left_knee_bend / (hip_ankle_dist_left + 0.001), right_knee_bend / (hip_ankle_dist_right + 0.001)])
        features.append(calculate_distance(keypoints['left_ankle'], keypoints['right_ankle']))
        left_arm_dist = calculate_distance(keypoints['left_shoulder'], keypoints['left_wrist'])
        right_arm_dist = calculate_distance(keypoints['right_shoulder'], keypoints['right_wrist'])
        features.append(abs(left_arm_dist - right_arm_dist) / (left_arm_dist + right_arm_dist + 0.001))
        left_leg_dist = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        right_leg_dist = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        features.append(abs(left_leg_dist - right_leg_dist) / (left_leg_dist + right_leg_dist + 0.001))
        return features
    except:
        return None

def pose_landmarks_from_frame(frame, pose_detector, smoother=None, debug=False):
    try:
        if USE_OLD_MEDIAPIPE:
            mp_pose, mp_draw = mp.solutions.pose, mp.solutions.drawing_utils    
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.process(rgb)
            if results.pose_landmarks:
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                landmarks = results.pose_landmarks.landmark
                if smoother:
                    landmarks = smoother.smooth(landmarks, list(KEYPOINT_INDICES.values()))
                return extract_keypoint_features(landmarks)
            else:
                if debug:
                    cv2.putText(frame, "Detecting... (move closer or better lighting)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                return None
        if USE_TASK_MEDIAPIPE:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.detect(Image(ImageFormat.SRGB, rgb))
            if results.pose_landmarks and len(results.pose_landmarks) > 0:
                top_pose = results.pose_landmarks[0]
                try:
                    drawing_utils.draw_landmarks(frame, top_pose, PoseLandmarksConnections.POSE_LANDMARKS)
                except Exception as e:
                    if debug:
                        print(f"Drawing error: {e}")
                if smoother:
                    top_pose = smoother.smooth(top_pose, list(KEYPOINT_INDICES.values()))
                return extract_keypoint_features(top_pose)
            else:
                if debug:
                    cv2.putText(frame, "Detecting... (move closer or better lighting)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                return None
    except Exception as e:
        if debug:
            print(f"Error in pose_landmarks_from_frame: {e}")
    return None

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    with open(model_path, "rb") as f:
        checkpoint = pickle.load(f)
    if "model" not in checkpoint or "label_encoder" not in checkpoint or "feature_size" not in checkpoint:
        raise ValueError("Invalid model format")
    return checkpoint

def run_live_inference(model_path, camera_index, stop_event=None, status_callback=None, debug=False):
    checkpoint = load_model(model_path)
    model, encoder, expected_features = checkpoint["model"], checkpoint["label_encoder"], checkpoint["feature_size"]
    print(f"Model expects {expected_features} features. Using 54 features.")
    pose_detector = create_pose_detector()
    smoother = KeypointSmoother(smoothing_factor=0.7, confidence_threshold=0.1)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")
    if status_callback:
        status_callback("Running")
    print("Starting activity recognition. Press ESC to exit.")
    if debug:
        print("Debug mode: ON - showing detection info")
    try:
        while cap.isOpened() and (stop_event is None or not stop_event.is_set()):
            ret, frame = cap.read()
            if not ret:
                break
            features = pose_landmarks_from_frame(frame, pose_detector, smoother, debug=debug)
            predicted_label, confidence = "No person detected", 0.0
            text_color = (0, 255, 0)  # Green for normal
            if features and len(features) == 54:
                X = np.array(features).reshape(1, -1)
                pred_index = model.predict(X)[0]
                predicted_label = encoder.inverse_transform([pred_index])[0]
                confidence = max(model.predict_proba(X)[0])
                text_color = (0, 255, 0)  # Green when detected
            elif features:
                predicted_label = f"Invalid landmarks ({len(features)} features)"
                text_color = (0, 165, 255)  # Orange for invalid
            else:
                text_color = (0, 255, 255)  # Yellow for searching
            cv2.putText(frame, f"Activity: {predicted_label} ({confidence:.2f})", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
            cv2.putText(frame, "Press ESC to exit", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imshow("Activity Recognition", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(pose_detector, "close"):
            pose_detector.close()
        if status_callback:
            status_callback("Stopped")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human Activity Recognition")
    parser.add_argument("--model", type=str, default="activity_model.pkl", help="Path to model file")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--debug", action="store_true", help="Show debug information")
    args = parser.parse_args()
    run_live_inference(args.model, args.camera, debug=args.debug)
