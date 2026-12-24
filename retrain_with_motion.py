#!/usr/bin/env python3
"""Train the activity model with real motion features and evaluate it honestly.

Neighbouring video frames are nearly identical, so a random train/test split
puts near-copies of the test frames in the training set and reports inflated
accuracy. Here each recording is held out in turn and predicted by a model
trained only on the other recordings.
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from motion_features import add_motion_features, recording_ids


def new_model():
    return RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42,
                                  n_jobs=-1, class_weight="balanced_subsample")


def held_out_predictions(X, y, recordings):
    """Predict every recording whose label also appears in another recording."""
    predictions, tested = np.full(len(y), -1), np.zeros(len(y), dtype=bool)
    for recording in np.unique(recordings):
        test = recordings == recording
        if not np.any(y[~test] == y[test][0]):
            continue  # the only recording of this activity: cannot be tested
        predictions[test] = new_model().fit(X[~test], y[~test]).predict(X[test])
        tested |= test
    return predictions, tested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="dataset.csv")
    parser.add_argument("--output", default="activity_model.pkl")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    labels = data.iloc[:, -1].astype(str).to_numpy()
    recordings = recording_ids(labels)
    X = add_motion_features(data.iloc[:, :-1].to_numpy(), recordings)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    print(f"{len(y)} frames in {recordings.max() + 1} recordings: {list(encoder.classes_)}")

    results = {}
    for name, columns in (("pose only", 54), ("pose + motion", 58)):
        predicted, tested = held_out_predictions(X[:, :columns], y, recordings)
        results[name] = accuracy_score(y[tested], predicted[tested])
        print(f"\n=== {name}: held-out accuracy {results[name]:.2%} ===")
        ids = np.arange(len(encoder.classes_))
        print(classification_report(y[tested], predicted[tested], labels=ids,
                                    target_names=encoder.classes_, zero_division=0))
        print(confusion_matrix(y[tested], predicted[tested], labels=ids))

    untested = sorted(set(labels[~tested]))
    if untested:
        print(f"\nNot tested (only one recording each): {untested}. Record more to evaluate them.")

    if args.evaluate_only:
        return
    checkpoint = {
        "model": new_model().fit(X, y),
        "label_encoder": encoder,
        "feature_count": X.shape[1],
        "accuracy": results["pose + motion"],
        "evaluation": "leave-one-recording-out",
        "untested_labels": untested,
    }
    with open(args.output, "wb") as f:
        pickle.dump(checkpoint, f)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
