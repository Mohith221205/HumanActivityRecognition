import argparse
import os
import pickle
import threading
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from motion_features import add_motion_features, recording_ids


def load_dataset(input_file):
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Dataset file not found: {input_file}")

    data = pd.read_csv(input_file)
    if data.shape[1] < 2:
        raise ValueError("Dataset must have at least one feature column plus label column")

    X = data.iloc[:, :-1].astype(float)
    y = data.iloc[:, -1].astype(str)

    print(f"Dataset loaded: {X.shape[0]} samples with {X.shape[1]} features per sample")
    print(f"Expected features: 58 (54 pose + 4 motion features)")
    print(f"Motion features: velocity, movement_variance, velocity_squared, velocity_above_threshold")
    
    # Handle both old (54) and new (58) feature formats
    if X.shape[1] == 54:
        print("INFO: Detected 54 pose features. Computing 4 motion features from frame order...")
        X = add_motion_features(X, recording_ids(y))
        print(f"Dataset expanded to: {X.shape[1]} features")
    elif X.shape[1] != 58:
        print(f"WARNING: Expected 58 or 54 features but found {X.shape[1]}")

    class_counts = Counter(y)
    print("\nLabel distribution:")
    for cls, cnt in class_counts.items():
        print(f"  {cls}: {cnt}")

    if len(class_counts) < 2:
        raise ValueError("Dataset must contain at least two activity labels for meaningful classification.")

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return X, y_encoded, encoder


def balance_dataset(X, y):
    counts = Counter(y)
    max_count = max(counts.values())

    if max_count / min(counts.values()) < 1.5:
        print("Dataset is reasonably balanced; no oversampling needed.")
        return X, y

    print("Applying simple oversampling to balance classes...")
    df = pd.DataFrame(X)
    df["label"] = y
    samples = []

    for cls, cnt in counts.items():
        class_df = df[df["label"] == cls]
        if cnt < max_count:
            oversampled = class_df.sample(max_count - cnt, replace=True, random_state=42)
            samples.append(oversampled)

    if samples:
        df = pd.concat([df] + samples, ignore_index=True)

    y_balanced = df["label"].values
    X_balanced = df.drop(columns=["label"]).values

    return X_balanced, y_balanced


def evaluate_and_dump(model, encoder, X_test, y_test, output_model):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test samples: {X_test.shape[0]}")
    print(f"Accuracy: {acc:.4f}")
    print("NOTE: random frame split, so this is optimistic. Use retrain_with_motion.py for held-out accuracy.")
    print("Classification report:\n", classification_report(y_test, y_pred, target_names=encoder.classes_))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    checkpoint = {
        "model": model,
        "label_encoder": encoder,
        "feature_size": X_test.shape[1],
        "activity_labels": list(encoder.classes_),
    }

    with open(output_model, "wb") as f:
        pickle.dump(checkpoint, f)

    print(f"Model saved to {output_model}")


def train_model(input_file, output_model, test_size, random_state, balance=False):
    print("Starting immediate training (default mode)...")
    X, y, encoder = load_dataset(input_file)

    if balance:
        X, y = balance_dataset(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(X_train, y_train)

    evaluate_and_dump(model, encoder, X_test, y_test, output_model)


def train_model_for_duration(input_file, output_model, test_size, random_state, duration_seconds, balance=False):
    if duration_seconds <= 0:
        raise ValueError("Duration must be a positive number of seconds")

    print(f"Starting timed training for {duration_seconds} seconds...")
    X, y, encoder = load_dataset(input_file)

    if balance:
        X, y = balance_dataset(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    base_estimators = 20
    model = RandomForestClassifier(
        n_estimators=base_estimators,
        warm_start=True,
        n_jobs=-1,
        random_state=random_state,
    )

    start_time = time.time()
    iteration = 0
    while True:
        iteration += 1
        print(f"Iteration {iteration}: training with {model.n_estimators} trees")
        model.fit(X_train, y_train)

        elapsed = time.time() - start_time
        if elapsed >= duration_seconds:
            print(f"Time is up ({elapsed:.1f} s), stopping training")
            break

        remaining = duration_seconds - elapsed
        if remaining <= 0:
            break

        model.n_estimators += base_estimators
        if model.n_estimators > 1000:
            model.n_estimators = 1000

        if time.time() - start_time >= duration_seconds:
            break

    evaluate_and_dump(model, encoder, X_test, y_test, output_model)


def start_gui():
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError:
        raise ImportError("tkinter is required for GUI mode; install it or use CLI mode")

    def on_start():
        try:
            duration = float(duration_entry.get())
            input_file = input_entry.get().strip() or "dataset.csv"
            output_model = output_entry.get().strip() or "activity_model.pkl"
            test_size = float(test_entry.get())
            random_state = int(random_entry.get())
        except Exception as e:
            messagebox.showerror("Invalid Input", f"Invalid configuration: {e}")
            return

        if duration <= 0:
            messagebox.showerror("Invalid Duration", "Duration must be greater than zero")
            return

        status_label.config(text="Training started...")

        def worker():
            try:
                train_model_for_duration(input_file, output_model, test_size, random_state, duration)
                status_label.config(text="Training complete. Model saved.")
            except Exception as err:
                status_label.config(text=f"Error: {err}")
                messagebox.showerror("Training Error", str(err))

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    root = tk.Tk()
    root.title("Activity Recognition Training")

    tk.Label(root, text="Dataset CSV:").grid(row=0, column=0, sticky="e")
    input_entry = tk.Entry(root, width=40)
    input_entry.insert(0, "dataset.csv")
    input_entry.grid(row=0, column=1, padx=5, pady=5)

    tk.Label(root, text="Output model (.pkl):").grid(row=1, column=0, sticky="e")
    output_entry = tk.Entry(root, width=40)
    output_entry.insert(0, "activity_model.pkl")
    output_entry.grid(row=1, column=1, padx=5, pady=5)

    tk.Label(root, text="Test Size (0-1):").grid(row=2, column=0, sticky="e")
    test_entry = tk.Entry(root, width=16)
    test_entry.insert(0, "0.2")
    test_entry.grid(row=2, column=1, sticky="w", padx=5, pady=5)

    tk.Label(root, text="Random State:").grid(row=3, column=0, sticky="e")
    random_entry = tk.Entry(root, width=16)
    random_entry.insert(0, "42")
    random_entry.grid(row=3, column=1, sticky="w", padx=5, pady=5)

    tk.Label(root, text="Duration (seconds):").grid(row=4, column=0, sticky="e")
    duration_entry = tk.Entry(root, width=16)
    duration_entry.insert(0, "30")
    duration_entry.grid(row=4, column=1, sticky="w", padx=5, pady=5)

    start_button = tk.Button(root, text="Start", command=on_start)
    start_button.grid(row=5, column=0, columnspan=2, pady=10)

    status_label = tk.Label(root, text="Ready")
    status_label.grid(row=6, column=0, columnspan=2, pady=5)

    root.mainloop()


def parse_args():
    parser = argparse.ArgumentParser(description="Train activity recognition model from pose dataset")
    parser.add_argument("--input", default="dataset.csv", help="Input dataset CSV path")
    parser.add_argument("--output", default="activity_model.pkl", help="Output model pickle path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random state")
    parser.add_argument("--duration", type=float, default=None, help="Training duration in seconds (for timer mode)")
    parser.add_argument("--balance", action="store_true", help="Apply class balancing (oversampling + class_weight)")
    parser.add_argument("--gui", action="store_true", help="Open a GUI with start/duration controls")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.gui:
        start_gui()
    elif args.duration is not None:
        train_model_for_duration(args.input, args.output, args.test_size, args.random_state, args.duration, balance=args.balance)
    else:
        train_model(args.input, args.output, args.test_size, args.random_state, balance=args.balance)
