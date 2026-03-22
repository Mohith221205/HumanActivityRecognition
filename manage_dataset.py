#!/usr/bin/env python3
"""Dataset Management Tool - View, Edit, Add, Delete Training Data"""

import os
import pickle
import cv2
import math
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat

# Configuration
TASK_MODEL_DIR = "models"
TASK_MODEL_NAME = "pose_landmarker_lite.task"
TASK_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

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

def ensure_pose_model():
    """Download pose model if not present"""
    model_path = os.path.join(TASK_MODEL_DIR, TASK_MODEL_NAME)
    os.makedirs(TASK_MODEL_DIR, exist_ok=True)
    
    if not os.path.exists(model_path):
        print(f"Downloading pose model...")
        try:
            import urllib.request
            urllib.request.urlretrieve(TASK_MODEL_URL, model_path)
        except Exception as e:
            print(f"Error downloading model: {e}")
            raise
    
    return model_path

def create_detector():
    """Create pose detector"""
    model_path = ensure_pose_model()
    
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    return vision.PoseLandmarker.create_from_options(options)

def calculate_distance(p1, p2):
    """Calculate Euclidean distance"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def extract_features_from_landmarks(landmarks):
    """Extract 54 features from landmarks"""
    try:
        if not landmarks or len(landmarks) < 29:
            return None
        
        keypoints = {}
        for name, idx in KEYPOINT_INDICES.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                if lm and hasattr(lm, 'x') and hasattr(lm, 'y'):
                    keypoints[name] = (float(lm.x), float(lm.y))
        
        if len(keypoints) < 15:
            return None
        
        features = []
        for name in KEYPOINT_NAMES:
            if name in keypoints:
                features.extend(keypoints[name])
            else:
                features.extend([0.0, 0.0])
        
        features.extend([
            abs(keypoints['left_hip'][1] - keypoints['left_knee'][1]),
            abs(keypoints['right_hip'][1] - keypoints['right_knee'][1]),
            abs(keypoints['left_knee'][1] - keypoints['left_ankle'][1]),
            abs(keypoints['right_knee'][1] - keypoints['right_ankle'][1]),
            abs(keypoints['left_shoulder'][1] - keypoints['left_hip'][1]),
            abs(keypoints['right_shoulder'][1] - keypoints['right_hip'][1])
        ])
        
        for j1, j2 in [
            ('left_shoulder', 'left_elbow'), ('right_shoulder', 'right_elbow'),
            ('left_elbow', 'left_wrist'), ('right_elbow', 'right_wrist'),
            ('left_hip', 'left_knee'), ('right_hip', 'right_knee'),
            ('left_knee', 'left_ankle'), ('right_knee', 'right_ankle')
        ]:
            features.append(calculate_distance(keypoints[j1], keypoints[j2]))
        
        features.extend([
            calculate_distance(keypoints['left_eye'], keypoints['right_eye']),
            calculate_distance(keypoints['left_shoulder'], keypoints['right_shoulder'])
        ])
        
        hip_y = (keypoints['left_hip'][1] + keypoints['right_hip'][1]) / 2
        shoulder_y = (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) / 2
        ankle_y = (keypoints['left_ankle'][1] + keypoints['right_ankle'][1]) / 2
        
        features.extend([abs(shoulder_y - hip_y), abs(hip_y - ankle_y), hip_y])
        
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
        
        features.append(calculate_distance(keypoints['left_ankle'], keypoints['right_ankle']))
        
        left_arm_dist = calculate_distance(keypoints['left_shoulder'], keypoints['left_wrist'])
        right_arm_dist = calculate_distance(keypoints['right_shoulder'], keypoints['right_wrist'])
        features.append(abs(left_arm_dist - right_arm_dist) / (left_arm_dist + right_arm_dist + 0.001))
        
        left_leg_dist = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        right_leg_dist = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        features.append(abs(left_leg_dist - right_leg_dist) / (left_leg_dist + right_leg_dist + 0.001))
        
        return features if len(features) == 54 else None
    except:
        return None

def view_dataset():
    """View current dataset statistics"""
    if not os.path.exists('dataset.csv'):
        print("No dataset found!")
        return
    
    df = pd.read_csv('dataset.csv')
    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    print(f"\nTotal samples: {len(df)}")
    print(f"Total features: {df.shape[1] - 1}\n")
    
    print("Samples per activity:")
    activity_counts = df['label'].value_counts()
    for activity, count in activity_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {activity:15s}: {count:4d} samples ({percentage:5.1f}%)")
    
    print("\n" + "=" * 70)

def draw_landmarks_on_image(frame, pose_landmarks):
    """Draw pose skeleton on frame"""
    try:
        h, w, c = frame.shape
        
        # Connection pairs for skeleton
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
        
        # Draw connections (lines)
        for start_idx, end_idx in connections:
            if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                start_lm = pose_landmarks[start_idx]
                end_lm = pose_landmarks[end_idx]
                
                start_pos = (int(start_lm.x * w), int(start_lm.y * h))
                end_pos = (int(end_lm.x * w), int(end_lm.y * h))
                
                cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)
        
        # Draw landmarks (circles)
        for landmark in pose_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        
        return frame
    except Exception as e:
        print(f"Error drawing landmarks: {e}")
        return frame

def add_data_to_activity(activity, num_repeats=5, camera_index=0):
    """Collect and add new data for a specific activity"""
    print(f"\n{'=' * 70}")
    print(f"COLLECTING DATA FOR: {activity.upper()}")
    print(f"{'=' * 70}")
    
    detector = create_detector()
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print("Cannot open camera!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    new_data = []
    
    for repeat in range(num_repeats):
        print(f"\n--- Repeat {repeat + 1}/{num_repeats} ---")
        print(f"Get ready to perform: {activity}")
        print("Press SPACE to start, ESC to skip, 'q' to quit")
        
        capturing = False
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            
            # Draw landmarks if detected
            if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                frame = draw_landmarks_on_image(frame, detection_result.pose_landmarks[0])
            
            status = "RECORDING" if capturing else "READY"
            color = (0, 255, 0) if capturing else (0, 255, 255)
            cv2.putText(frame, f"Status: {status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Activity: {activity}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(frame, f"Frames: {frame_count}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(frame, "SPACE=Start/Stop, ESC=Skip, q=Quit", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow(f"Collecting {activity}", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE
                capturing = not capturing
                if capturing:
                    print("  → Recording started")
                else:
                    print(f"  → Recording stopped ({frame_count} frames)")
            
            elif key == 27:  # ESC
                print("  → Skipped this repeat")
                break
            
            elif key == ord('q'):  # q
                print("Exiting...")
                cap.release()
                cv2.destroyAllWindows()
                return new_data
            
            if capturing and detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                landmarks = detection_result.pose_landmarks[0]
                features = extract_features_from_landmarks(landmarks)
                
                if features and len(features) == 54:
                    new_data.append({'features': features, 'activity': activity})
                    frame_count += 1
        
        print(f"  Collected {frame_count} frames for repeat {repeat + 1}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    if new_data:
        print(f"\n✓ Collected {len(new_data)} total frames for '{activity}'")
        return new_data
    else:
        print("No data collected.")
        return None

def save_new_data(new_data):
    """Save new data to existing dataset"""
    if not new_data:
        print("No new data to save.")
        return
    
    # Convert to DataFrame
    new_df = pd.DataFrame([
        {**{f'feature_{i}': f['features'][i] for i in range(54)}, 
         'label': f['activity']}
        for f in new_data
    ])
    
    # Load existing dataset or create new
    if os.path.exists('dataset.csv'):
        df = pd.read_csv('dataset.csv')
        df = pd.concat([df, new_df], ignore_index=True)
        print(f"Added {len(new_df)} samples to existing dataset")
    else:
        df = new_df
        print(f"Created new dataset with {len(new_df)} samples")
    
    df = df.reset_index(drop=True)
    df.to_csv('dataset.csv', index=False)
    print(f"✓ Dataset saved: {len(df)} total samples")

def delete_activity_data(activity):
    """Delete all data for a specific activity"""
    if not os.path.exists('dataset.csv'):
        print("No dataset found!")
        return
    
    df = pd.read_csv('dataset.csv')
    original_count = len(df[df['label'] == activity])
    
    df = df[df['label'] != activity]
    df = df.reset_index(drop=True)
    df.to_csv('dataset.csv', index=False)
    
    print(f"✓ Deleted {original_count} samples of '{activity}'")
    print(f"  Remaining samples: {len(df)}")

def delete_by_count(activity, num_samples):
    """Delete specified number of samples from an activity"""
    if not os.path.exists('dataset.csv'):
        print("No dataset found!")
        return
    
    df = pd.read_csv('dataset.csv')
    activity_data = df[df['label'] == activity]
    
    if len(activity_data) < num_samples:
        print(f"Only {len(activity_data)} samples of '{activity}' exist!")
        return
    
    # Remove last num_samples rows
    indices_to_remove = activity_data.tail(num_samples).index
    df = df.drop(indices_to_remove)
    df = df.reset_index(drop=True)
    df.to_csv('dataset.csv', index=False)
    
    print(f"✓ Deleted {num_samples} samples from '{activity}'")
    print(f"  Remaining: {len(df[df['label'] == activity])} samples of '{activity}'")

def retrain_model():
    """Retrain model with updated dataset"""
    if not os.path.exists('dataset.csv'):
        print("No dataset found!")
        return
    
    print("\nLoading dataset...")
    df = pd.read_csv('dataset.csv')
    
    # Prepare features and labels
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    X = df[feature_cols].values
    y = df['label'].values
    
    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Activities: {np.unique(y)}")
    
    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Train model
    print("Training RandomForest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X, y_encoded)
    
    # Save model
    checkpoint = {
        "model": model,
        "label_encoder": encoder,
        "feature_size": len(feature_cols)
    }
    
    with open('activity_model.pkl', 'wb') as f:
        pickle.dump(checkpoint, f)
    
    print("✓ Model trained and saved!")
    print(f"  Classes: {list(encoder.classes_)}")
    print(f"  Model accuracy (training): {model.score(X, y_encoded):.2%}")

def menu():
    """Main menu"""
    while True:
        print("\n" + "=" * 70)
        print("DATASET MANAGEMENT TOOL")
        print("=" * 70)
        print("\n1. View dataset statistics")
        print("2. Add new data to activity")
        print("3. Delete data from activity")
        print("4. Delete specific number of samples")
        print("5. Retrain model with updated data")
        print("6. Exit")
        print("\n" + "-" * 70)
        
        choice = input("Select option (1-6): ").strip()
        
        if choice == '1':
            view_dataset()
        
        elif choice == '2':
            activity = input("Enter activity name (standing/walking/sitting): ").strip().lower()
            try:
                repeats = int(input("Number of repeats (default 5): ") or 5)
            except:
                repeats = 5
            
            print(f"\nStarting data collection for '{activity}'...")
            new_data = add_data_to_activity(activity, repeats)
            
            if new_data:
                save = input("\nSave this data? (y/n): ").strip().lower()
                if save == 'y':
                    save_new_data(new_data)
                    retrain = input("Retrain model now? (y/n): ").strip().lower()
                    if retrain == 'y':
                        retrain_model()
        
        elif choice == '3':
            activity = input("Enter activity to delete completely (standing/walking/sitting): ").strip().lower()
            confirm = input(f"Are you sure? This will delete ALL data for '{activity}' (y/n): ").strip().lower()
            if confirm == 'y':
                delete_activity_data(activity)
        
        elif choice == '4':
            activity = input("Enter activity name: ").strip().lower()
            try:
                num = int(input("Number of samples to delete: "))
                confirm = input(f"Delete {num} samples from '{activity}'? (y/n): ").strip().lower()
                if confirm == 'y':
                    delete_by_count(activity, num)
            except ValueError:
                print("Invalid number!")
        
        elif choice == '5':
            confirm = input("Retrain model with current dataset? (y/n): ").strip().lower()
            if confirm == 'y':
                retrain_model()
        
        elif choice == '6':
            print("Goodbye!")
            break
        
        else:
            print("Invalid option!")

if __name__ == "__main__":
    try:
        menu()
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
