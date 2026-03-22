#!/usr/bin/env python3
"""
Web Interface for Activity Recognition Training
Provides UI for data collection with real-time pose detection
"""

from flask import Flask, render_template, jsonify, request, Response
import cv2
import numpy as np
import json
import os
import csv
from mediapipe.python.solutions import pose as mp_pose
from mediapipe.python.solutions import drawing_utils as mp_drawing
from threading import Thread
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables
camera = None
pose_detector = None
is_recording = False
current_activity = None
frames_captured = 0
target_frames = 0
dataset_file = 'dataset.csv'

class CameraManager:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.frame = None
        self.landmarks = None
        
    def get_frame(self):
        """Capture and process frame"""
        ret, frame = self.cap.read()
        if not ret:
            return None
            
        # Flip for selfie view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Detect pose
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        # Draw skeleton if detected
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(thickness=2)
            )
            self.landmarks = results.pose_landmarks
        
        self.frame = frame
        return frame, results.pose_landmarks
    
    def get_jpeg(self):
        """Get frame as JPEG for streaming"""
        if self.frame is None:
            return None
        ret, jpeg = cv2.imencode('.jpg', self.frame)
        return jpeg.tobytes() if ret else None
    
    def close(self):
        """Release camera"""
        if self.cap:
            self.cap.release()
        if self.pose:
            self.pose.close()

# Initialize camera
camera = CameraManager()

def setup_csv():
    """Create CSV with headers if it doesn't exist"""
    if not os.path.exists(dataset_file):
        with open(dataset_file, 'w', newline='') as f:
            # 27 keypoints * 2 (x, y) = 54 features + 1 label
            headers = [f"kp{i//2}_{['x','y'][i%2]}" for i in range(54)]
            headers.append('Label')
            writer = csv.writer(f)
            writer.writerow(headers)

def extract_features(landmarks):
    """Extract 54 features from pose landmarks"""
    if not landmarks:
        return None
    features = []
    for lm in landmarks.landmark:
        features.extend([lm.x, lm.y])
    return features

def record_data():
    """Record frames in background"""
    global is_recording, frames_captured, current_activity
    
    frames_captured = 0
    start_time = time.time()
    
    while is_recording and frames_captured < target_frames:
        frame, landmarks = camera.get_frame()
        
        if landmarks:
            features = extract_features(landmarks)
            if features:
                # Save to CSV
                features.append(current_activity)
                with open(dataset_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(features)
                frames_captured += 1
        
        # Small delay to control frame rate
        time.sleep(0.03)
    
    elapsed = time.time() - start_time
    print(f"✓ Captured {frames_captured} frames in {elapsed:.1f}s for '{current_activity}'")

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/api/status')
def status():
    """Get recording status"""
    return jsonify({
        'recording': is_recording,
        'frames_captured': frames_captured,
        'target_frames': target_frames,
        'current_activity': current_activity
    })

@app.route('/api/start-recording', methods=['POST'])
def start_recording():
    """Start recording data"""
    global is_recording, current_activity, target_frames, frames_captured
    
    data = request.json
    activity = data.get('activity', '').strip()
    frames = data.get('frames', 100)
    
    if not activity:
        return jsonify({'success': False, 'error': 'Activity name required'})
    
    if frames < 10 or frames > 10000:
        return jsonify({'success': False, 'error': 'Frames must be between 10 and 10000'})
    
    current_activity = activity
    target_frames = frames
    frames_captured = 0
    is_recording = True
    
    # Start recording in background thread
    record_thread = Thread(target=record_data, daemon=True)
    record_thread.start()
    
    return jsonify({
        'success': True,
        'message': f'Started recording {frames} frames for {activity}'
    })

@app.route('/api/stop-recording', methods=['POST'])
def stop_recording():
    """Stop recording data"""
    global is_recording
    is_recording = False
    return jsonify({
        'success': True,
        'frames_captured': frames_captured,
        'message': f'Stopped recording. Captured {frames_captured} frames.'
    })

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        while True:
            frame, landmarks = camera.get_frame()
            if frame is None:
                continue
            
            # Add recording info overlay
            if is_recording:
                color = (0, 255, 0)  # Green
                cv2.putText(frame, f'RECORDING: {current_activity}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.putText(frame, f'Frames: {frames_captured}/{target_frames}', (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
                # Progress bar
                progress = int((frames_captured / target_frames) * 300) if target_frames > 0 else 0
                cv2.rectangle(frame, (10, 100), (10 + 300, 130), (100, 100, 100), 2)
                cv2.rectangle(frame, (10, 100), (10 + progress, 130), color, -1)
            else:
                cv2.putText(frame, 'Ready to record', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/get-dataset-info')
def get_dataset_info():
    """Get dataset statistics"""
    if not os.path.exists(dataset_file):
        return jsonify({'total_samples': 0, 'activities': []})
    
    try:
        import pandas as pd
        df = pd.read_csv(dataset_file)
        activities = df['Label'].value_counts().to_dict()
        return jsonify({
            'total_samples': len(df),
            'activities': activities
        })
    except:
        return jsonify({'total_samples': 0, 'activities': {}})

@app.route('/api/clear-dataset', methods=['POST'])
def clear_dataset():
    """Clear the dataset"""
    if os.path.exists(dataset_file):
        os.remove(dataset_file)
        setup_csv()
        return jsonify({'success': True, 'message': 'Dataset cleared'})
    return jsonify({'success': False, 'error': 'No dataset found'})

@app.route('/api/train-model', methods=['POST'])
def train_model():
    """Train the model with collected data"""
    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        import pickle
        
        if not os.path.exists(dataset_file):
            return jsonify({'success': False, 'error': 'No dataset found'})
        
        # Load data
        df = pd.read_csv(dataset_file)
        X = df.iloc[:, :-1].values
        y = df['Label'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = RandomForestClassifier(n_estimators=200, max_depth=15, 
                                      random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Get accuracy
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        
        # Save model
        with open('activity_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        return jsonify({
            'success': True,
            'train_accuracy': f'{train_acc:.2%}',
            'test_accuracy': f'{test_acc:.2%}',
            'message': f'Model trained! Accuracy: {test_acc:.2%}'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    setup_csv()
    try:
        app.run(debug=True, host='localhost', port=5000)
    finally:
        camera.close()
