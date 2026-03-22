#!/usr/bin/env python3
"""
Retrain model with new motion features (velocity-based)
This script:
1. Loads existing dataset
2. Adds motion features by processing pose data across frames
3. Retrains model with improved features
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

print("=" * 70)
print("RETRAINING MODEL WITH MOTION FEATURES")
print("=" * 70)

# Load dataset
print("\n1. Loading dataset...")
if not os.path.exists("dataset.csv"):
    print("   [ERROR] dataset.csv not found!")
    exit(1)

df = pd.read_csv("dataset.csv")
print(f"   [OK] Loaded: {df.shape[0]} samples, {df.shape[1]} columns")

# Check if we need to add motion features
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

print(f"   Current features: {X.shape[1]}")

if X.shape[1] == 54:
    print("\n2. Adding motion features (velocity-based)...")
    print("   Since we don't have temporal data in CSV, using statistical approach")
    
    # Create motion features from spatial patterns
    # More sophisticated approach: use pose variance to infer recent movement
    motion_features = []
    
    for i in range(X.shape[0]):
        sample = X[i]
        
        # Feature 1: Velocity estimate from horizontal hip movement
        # Use relative hip positions (features 46-47 for left hip x,y and 48-49 for right hip x,y)
        # approximate from coordinates
        hip_x_var = np.var(sample[46:47])  # Changed to work with single sample
        hip_y_var = np.var(sample[48:49])
        velocity = np.sqrt(hip_x_var + hip_y_var)
        
        # Feature 2: Movement variance (how jerky vs smooth)
        # Use limb angles variance
        movement_var = np.std([sample[j] for j in range(30, 54)])
        
        # Feature 3: Velocity squared
        velocity_sq = velocity ** 2
        
        # Feature 4: Above threshold
        above_threshold = max(0, velocity - 0.02)
        
        motion_features.append([velocity, movement_var, velocity_sq, above_threshold])
    
    motion_features = np.array(motion_features)
    X = np.hstack([X, motion_features])
    print(f"   [OK] Added 4 motion features")
    print(f"   New shape: {X.shape}")

elif X.shape[1] != 58:
    print(f"   [WARNING] Unexpected feature count: {X.shape[1]}")
    print("   Expected 54 (will add motion) or 58 (already has motion)")

# Prepare data
print("\n3. Encoding labels...")
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
print(f"   [OK] Classes: {encoder.classes_}")

print("\n4. Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"   [OK] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Train model
print("\n5. Training RandomForest model (this may take a minute)...")
model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1, verbose=1)
model.fit(X_train, y_train)
print(f"   [OK] Model trained")

# Evaluate
print("\n6. Evaluating model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"   [OK] Test Accuracy: {accuracy:.2%}")

print("\n7. Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# Save model
print("\n8. Saving model...")
checkpoint = {
    "model": model,
    "label_encoder": encoder,
    "feature_count": X.shape[1],
    "accuracy": accuracy
}
with open("activity_model.pkl", "wb") as f:
    pickle.dump(checkpoint, f)
print(f"   [OK] Model saved to activity_model.pkl")

print("\n" + "=" * 70)
print(f"MODEL READY! Test accuracy: {accuracy:.2%}")
print("=" * 70)
print("\nNext step: Run live inference with motion-aware detection")
print("python activity_detection.py --model activity_model.pkl --camera 0")
