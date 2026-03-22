import argparse
import csv
import os
import time
import threading
import urllib.request
import math

import cv2
import numpy as np

TASK_MODEL_DIR = "models"
TASK_MODEL_NAME = "pose_landmarker_lite.task"
TASK_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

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
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if not os.path.exists(model_path):
        print(f"Downloading task model to {model_path}...")
        urllib.request.urlretrieve(TASK_MODEL_URL, model_path)
        print("Download completed.")


def create_pose_detector():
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
            print(f"⚠️  Smoothing error (returning original): {e}")
            return landmarks
    
    def reset(self):
        """Reset smoother state (useful when switching activities)."""
        self.smoothed_keypoints = None


def extract_keypoint_features(landmarks):
    """
    Extract enhanced features to better distinguish activities, especially standing vs walking.
    
    Features:
    - x, y for each of 15 keypoints (30 features)
    - Relative heights between connected joints (6 features)
    - Distances between connected joints (8 features)
    - Body posture features (3 features): hip height, shoulder-hip distance, hip-ankle distance
    - Knee bend angles (2 features): left and right knee bend
    - Leg spread (1 feature): distance between ankles
    - Body symmetry (2 features): left-right asymmetry in legs and arms
    - Hip position (1 feature): hip y-coordinate relative to body
    Total: 54 features (improved from 46)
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
                    # Skip invalid landmarks
                    pass
        
        if len(keypoints) < 15:
            return None
        
        features = []
        
        # 1. Add x, y coordinates for each keypoint (30 features)
        for name in KEYPOINT_NAMES:
            x, y = keypoints[name]
            features.append(x)
            features.append(y)
        
        # 2. Add relative height features (vertical distances, y-axis) (6 features)
        features.append(abs(keypoints['left_hip'][1] - keypoints['left_knee'][1]))
        features.append(abs(keypoints['right_hip'][1] - keypoints['right_knee'][1]))
        features.append(abs(keypoints['left_knee'][1] - keypoints['left_ankle'][1]))
        features.append(abs(keypoints['right_knee'][1] - keypoints['right_ankle'][1]))
        features.append(abs(keypoints['left_shoulder'][1] - keypoints['left_hip'][1]))
        features.append(abs(keypoints['right_shoulder'][1] - keypoints['right_hip'][1]))
        
        # 3. Add distance features between connected joints (8 features)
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
        
        # 5. STANDING vs WALKING features - Body posture (3 new features)
        # Hip height relative to shoulder (lower = bending/sitting, higher = standing)
        hip_y = (keypoints['left_hip'][1] + keypoints['right_hip'][1]) / 2
        shoulder_y = (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) / 2
        ankle_y = (keypoints['left_ankle'][1] + keypoints['right_ankle'][1]) / 2
        
        features.append(abs(shoulder_y - hip_y))  # Torso length
        features.append(abs(hip_y - ankle_y))     # Leg length
        features.append(hip_y)                      # Hip height (absolute position)
        
        # 6. KNEE BEND ANGLES (2 new features) - Standing has straight legs, walking has bent knees
        # Angle approximation: how close knee is to line between hip and ankle
        left_knee_bend = calculate_distance(keypoints['left_knee'], keypoints['left_hip']) + calculate_distance(keypoints['left_knee'], keypoints['left_ankle'])
        right_knee_bend = calculate_distance(keypoints['right_knee'], keypoints['right_hip']) + calculate_distance(keypoints['right_knee'], keypoints['right_ankle'])
        hip_ankle_dist_left = calculate_distance(keypoints['left_hip'], keypoints['left_ankle'])
        hip_ankle_dist_right = calculate_distance(keypoints['right_hip'], keypoints['right_ankle'])
        
        # Knee bend ratio (closer to 1 = straight leg, >1 = bent leg)
        features.append(left_knee_bend / (hip_ankle_dist_left + 0.001))
        features.append(right_knee_bend / (hip_ankle_dist_right + 0.001))
        
        # 7. LEG SPREAD (1 new feature) - Walking has wider leg spread than standing
        leg_spread = calculate_distance(keypoints['left_ankle'], keypoints['right_ankle'])
        features.append(leg_spread)
        
        # 8. BODY SYMMETRY (2 new features) - How different left side is from right side
        # This helps with sitting (asymmetric) vs standing (symmetric)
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
        # If feature extraction fails, return None instead of crashing
        return None


def pose_landmarks_from_frame(frame, pose_detector, smoother=None):
    """Extract pose landmarks with optional smoothing, return features from 15 keypoints"""
    try:
        if USE_OLD_MEDIAPIPE:
            mp_pose = mp.solutions.pose
            mp_draw = mp.solutions.drawing_utils
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.process(rgb)
            if not results.pose_landmarks:
                return None
            
            # Apply smoothing if provided
            landmarks = results.pose_landmarks.landmark
            if smoother is not None:
                landmarks = smoother.smooth(landmarks, list(KEYPOINT_INDICES.values()))
            
            # Safely draw landmarks (don't fail extraction if drawing fails)
            try:
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            except Exception as e:
                print(f"⚠️  Warning: Drawing failed but will continue: {e}")
            
            features = extract_keypoint_features(landmarks)
            return features

        # NEW MediaPipe Vision API
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(ImageFormat.SRGB, rgb)
        results = pose_detector.detect(mp_image)
        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            return None
        
        # Apply smoothing if provided
        top_pose = results.pose_landmarks[0]
        if smoother is not None:
            top_pose = smoother.smooth(top_pose, list(KEYPOINT_INDICES.values()))
        
        # Safely draw landmarks (don't fail extraction if drawing fails)
        try:
            drawing_utils.draw_landmarks(frame, top_pose, PoseLandmarksConnections.POSE_LANDMARKS)
        except Exception as e:
            print(f"⚠️  Warning: Drawing failed but will continue: {e}")
        
        features = extract_keypoint_features(top_pose)
        return features
    
    except Exception as e:
        print(f"⚠️  Pose detection error: {e}")
        return None


def capture_pose_data(activity, output_file, max_frames, max_seconds, camera_index):
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    header_needed = not os.path.exists(output_file) or os.path.getsize(output_file) == 0

    pose_detector = create_pose_detector()
    smoother = KeypointSmoother(smoothing_factor=0.7, confidence_threshold=0.1)  # Very permissive - accept almost all keypoints
    
    try:
        with open(output_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            if header_needed:
                # 54 features: 30 (x,y coords) + 6 (heights) + 8 (distances) + 2 (widths) + 3 (posture) + 2 (knee_bend) + 1 (leg_spread) + 2 (symmetry)
                cols = [f"feature_{i}" for i in range(54)] + ["label"]
                writer.writerow(cols)

            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera index {camera_index}")

            start_time = time.time()
            frame_count = 0
            successful_frames = 0

            print(f"Capturing activity '{activity}' into '{output_file}'")
            print(f"Target: {max_frames} frames or {max_seconds} seconds")
            print(f"Using keypoint smoothing to reduce jitter...")

            while cap.isOpened():
                if max_frames and frame_count >= max_frames:
                    print("Reached target frame count.")
                    break
                if max_seconds and (time.time() - start_time) >= max_seconds:
                    print("Reached target duration.")
                    break

                ret, frame = cap.read()
                if not ret:
                    print("Frame grab failed; stopping.")
                    break

                features = pose_landmarks_from_frame(frame, pose_detector, smoother)
                if features is not None and len(features) == 54:
                    writer.writerow(features + [activity])
                    successful_frames += 1

                frame_count += 1

                # Display status on frame
                elapsed = time.time() - start_time
                cv2.putText(frame, f"Activity: {activity}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Frames: {successful_frames}/{max_frames if max_frames else 'inf'}", 
                           (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Time: {elapsed:.1f}s/{max_seconds if max_seconds else 'inf'}s", 
                           (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, "Smoothing active (noise filtered)", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 200), 1)
                
                cv2.imshow("Pose Capture", frame)

                if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                    break

            cap.release()
            cv2.destroyAllWindows()

        print(f"Completed: {successful_frames} valid frames written out of {frame_count} total frames.")
    finally:
        if hasattr(pose_detector, "close"):
            pose_detector.close()


def capture_activity_repeated(activity, output_file, frames, seconds, repeats, camera_index, delete_existing=False):
    if delete_existing and os.path.exists(output_file):
        print(f"Deleting existing file: {output_file}")
        os.remove(output_file)

    for i in range(repeats):
        print(f"\n{'='*60}")
        print(f"Capture Round {i+1}/{repeats} for activity '{activity}'")
        print(f"{'='*60}")
        capture_pose_data(activity, output_file, frames, seconds, camera_index)
        if i < repeats - 1:
            print("Press ENTER to start the next round...")
            input()


# Global variables for GUI state management
gui_state = {
    'current_repeat': 0,
    'total_repeats': 0,
    'activity': '',
    'output_file': '',
    'frames': 0,
    'seconds': 0,
    'camera': 0,
    'delete_existing': False,
    'started': False
}


def run_gui():
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError:
        raise ImportError("tkinter is required for GUI mode. Install it or use CLI mode")

    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("Live Pose Data Capture (15 Keypoints)")
    root.geometry("500x500")

    # Input fields
    tk.Label(root, text="Activity Name:", font=("Arial", 12, "bold")).grid(row=0, column=0, sticky="e", padx=10, pady=10)
    activity_entry = tk.Entry(root, width=30, font=("Arial", 11))
    activity_entry.insert(0, "walking")
    activity_entry.grid(row=0, column=1, padx=10, pady=10)

    tk.Label(root, text="Output CSV:", font=("Arial", 12, "bold")).grid(row=1, column=0, sticky="e", padx=10, pady=10)
    output_entry = tk.Entry(root, width=30, font=("Arial", 11))
    output_entry.insert(0, "dataset.csv")
    output_entry.grid(row=1, column=1, padx=10, pady=10)

    tk.Label(root, text="Frames per session:", font=("Arial", 12, "bold")).grid(row=2, column=0, sticky="e", padx=10, pady=10)
    frames_entry = tk.Entry(root, width=10, font=("Arial", 11))
    frames_entry.insert(0, "1000")
    frames_entry.grid(row=2, column=1, sticky="w", padx=10, pady=10)

    tk.Label(root, text="Seconds per session:", font=("Arial", 12, "bold")).grid(row=3, column=0, sticky="e", padx=10, pady=10)
    seconds_entry = tk.Entry(root, width=10, font=("Arial", 11))
    seconds_entry.insert(0, "30")
    seconds_entry.grid(row=3, column=1, sticky="w", padx=10, pady=10)

    tk.Label(root, text="Camera Index:", font=("Arial", 12, "bold")).grid(row=4, column=0, sticky="e", padx=10, pady=10)
    camera_entry = tk.Entry(root, width=10, font=("Arial", 11))
    camera_entry.insert(0, "0")
    camera_entry.grid(row=4, column=1, sticky="w", padx=10, pady=10)

    tk.Label(root, text="Total Sessions:", font=("Arial", 12, "bold")).grid(row=5, column=0, sticky="e", padx=10, pady=10)
    repeats_entry = tk.Entry(root, width=10, font=("Arial", 11))
    repeats_entry.insert(0, "5")
    repeats_entry.grid(row=5, column=1, sticky="w", padx=10, pady=10)

    delete_var = tk.IntVar()
    tk.Checkbutton(root, text="Delete existing file before first capture", variable=delete_var, font=("Arial", 10)).grid(row=6, column=0, columnspan=2, sticky="w", padx=10, pady=10)

    # Session progress and status
    progress_label = tk.Label(root, text="Session: 0/0", font=("Arial", 12, "bold"), fg="blue")
    progress_label.grid(row=7, column=0, columnspan=2, padx=10, pady=10)

    # START button for each session
    def start_single_capture():
        if not gui_state['started']:
            # First time initialization
            try:
                gui_state['activity'] = activity_entry.get().strip()
                gui_state['output_file'] = output_entry.get().strip() or "dataset.csv"
                gui_state['frames'] = int(frames_entry.get())
                gui_state['seconds'] = int(seconds_entry.get())
                gui_state['camera'] = int(camera_entry.get())
                gui_state['total_repeats'] = int(repeats_entry.get())
                gui_state['delete_existing'] = delete_var.get() == 1
                
                if not gui_state['activity']:
                    messagebox.showerror("Input required", "Activity label cannot be empty")
                    return
                
                if gui_state['total_repeats'] < 1:
                    messagebox.showerror("Invalid repeats", "Total sessions must be at least 1")
                    return
                
                # Delete file if requested (only on first session)
                if gui_state['delete_existing'] and os.path.exists(gui_state['output_file']):
                    print(f"Deleting existing file: {gui_state['output_file']}")
                    os.remove(gui_state['output_file'])
                
                gui_state['started'] = True
                gui_state['current_repeat'] = 0
                
                # Disable input fields after first start
                activity_entry.config(state="disabled")
                output_entry.config(state="disabled")
                frames_entry.config(state="disabled")
                seconds_entry.config(state="disabled")
                camera_entry.config(state="disabled")
                repeats_entry.config(state="disabled")
                delete_var_widget.config(state="disabled")
            
            except ValueError:
                messagebox.showerror("Invalid input", "Please check your numeric inputs")
                return
        
        if gui_state['current_repeat'] >= gui_state['total_repeats']:
            messagebox.showinfo("Complete", f"All {gui_state['total_repeats']} sessions completed!")
            # Reset for next activity
            gui_state['started'] = False
            gui_state['current_repeat'] = 0
            activity_entry.config(state="normal")
            output_entry.config(state="normal")
            frames_entry.config(state="normal")
            seconds_entry.config(state="normal")
            camera_entry.config(state="normal")
            repeats_entry.config(state="normal")
            delete_var_widget.config(state="normal")
            progress_label.config(text="Session: 0/0")
            status_label.config(text="Ready for next activity")
            start_btn.config(text="START SESSION 1")
            return
        
        gui_state['current_repeat'] += 1
        progress_label.config(text=f"Session: {gui_state['current_repeat']}/{gui_state['total_repeats']}")
        status_label.config(text=f"Capturing session {gui_state['current_repeat']}...")
        start_btn.config(state="disabled")
        
        def worker():
            try:
                capture_pose_data(
                    gui_state['activity'],
                    gui_state['output_file'],
                    gui_state['frames'],
                    gui_state['seconds'],
                    gui_state['camera']
                )
                
                # Update UI after capture
                if gui_state['current_repeat'] >= gui_state['total_repeats']:
                    status_label.config(text=f"Session {gui_state['current_repeat']} complete! Click START for next activity or close.")
                    start_btn.config(text="NEXT ACTIVITY", state="normal")
                else:
                    next_session = gui_state['current_repeat'] + 1
                    status_label.config(text=f"Session {gui_state['current_repeat']} complete! Click START for session {next_session}")
                    start_btn.config(text=f"START SESSION {next_session}", state="normal")
            except Exception as e:
                status_label.config(text=f"Error: {e}")
                messagebox.showerror("Capture error", str(e))
                start_btn.config(state="normal")
        
        threading.Thread(target=worker, daemon=True).start()
    
    start_btn = tk.Button(root, text="START SESSION 1", command=start_single_capture, 
                         bg="green", fg="white", font=("Arial", 12, "bold"), width=30)
    start_btn.grid(row=8, column=0, columnspan=2, padx=10, pady=15)

    status_label = tk.Label(root, text="Ready - Press START to begin first session", font=("Arial", 10), fg="blue")
    status_label.grid(row=9, column=0, columnspan=2, padx=10, pady=5)

    # Keep reference to delete_var_widget for disabling
    delete_var_widget = root.grid_slaves(row=6, column=0)[0]

    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture pose data for activity recognition with 15 keypoints")
    parser.add_argument("--gui", action="store_true", help="Launch GUI mode")
    parser.add_argument("--activity", default="walking", help="Activity label")
    parser.add_argument("--output", default="dataset.csv", help="Output CSV file")
    parser.add_argument("--frames", type=int, default=1000, help="Frames per session")
    parser.add_argument("--seconds", type=int, default=30, help="Seconds per session")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--repeats", type=int, default=5, help="Number of capture sessions")
    parser.add_argument("--delete", action="store_true", help="Delete existing output file before capturing")

    args = parser.parse_args()

    if args.gui:
        run_gui()
    else:
        capture_activity_repeated(args.activity, args.output, args.frames, args.seconds, args.repeats, args.camera, delete_existing=args.delete)
