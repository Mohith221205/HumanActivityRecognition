"""Held-out evaluation and final training."""

import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from . import features
from .data import ROOT
from .models import CANDIDATES, Familiarity

MODEL_PATH = ROOT / "models" / "activity.joblib"
FORMAT = 3
MIN_CONFIDENCE = 0.55  # below this the live system says "uncertain"
TRAIN_SPEEDS = (0.75, 1.0, 1.33)
TRAIN_HOP = 0.8        # sparser than testing: neighbouring windows are near-copies
DEFAULT_MODELS = ("random-forest", "logistic-regression")
MIN_WINDOWS = 20       # an activity needs this much usable data to be learned


class Dataset:
    """Windows cut from every recording, plus augmented copies for training."""

    def __init__(self, sessions):
        self.sessions, self.coverage = [], {}
        plain, augmented = [], []
        rng = np.random.default_rng(0)
        for s in sessions:
            windows, possible = features.session_windows(s)
            self.coverage[s.name] = (len(windows), possible)
            if not len(windows):
                continue
            copies = np.concatenate([features.session_windows(s, hop=TRAIN_HOP, speed=v)[0]
                                     for v in TRAIN_SPEEDS])
            copies = np.concatenate([copies, features.mirror(copies)])
            copies = features.rotate(copies, rng.normal(0, np.radians(5), len(copies)))
            self.sessions.append(s)
            plain.append(windows)
            augmented.append(copies)

        totals = {}
        for s, w in zip(self.sessions, plain):
            totals[s.activity] = totals.get(s.activity, 0) + len(w)
        self.too_small = sorted(a for a, n in totals.items() if n < MIN_WINDOWS)
        keep = [i for i, s in enumerate(self.sessions) if s.activity not in self.too_small]
        self.sessions = [self.sessions[i] for i in keep]
        self.plain = [plain[i] for i in keep]
        self.augmented = [augmented[i] for i in keep]
        self.activities = sorted({s.activity for s in self.sessions})

        self.owner = np.concatenate([[s.group] * len(w) for s, w in
                                     zip(self.sessions, self.augmented)]) if keep else np.array([])
        self.labels = np.concatenate([[s.activity] * len(w) for s, w in
                                      zip(self.sessions, self.augmented)]) if keep else np.array([])

    def prepared(self, name):
        """Training input for one kind of model, in the order of `labels`."""
        return CANDIDATES[name]().prepare(np.concatenate(self.augmented))


def _fold(name, prepared, labels, owner, group, tests):
    """Train without one group, then predict its recordings."""
    if name == "temporal-cnn":
        import torch
        torch.set_num_threads(1)
    keep = owner != group
    tests = [t for t in tests if t[1] in labels[keep]]
    if not tests or len(set(labels[keep])) < 2:
        return []  # nothing here can be tested fairly
    model = CANDIDATES[name]().fit(prepared[keep], labels[keep])
    results = []
    for session_name, activity, windows in tests:
        p = model.predict_proba(windows)
        results.append((session_name, activity, model.classes_[p.argmax(1)], p.max(1)))
    return results


def evaluate(dataset, names=DEFAULT_MODELS, jobs=None):
    """Leave one group out: a person if known, otherwise a recording."""
    groups = sorted({s.group for s in dataset.sessions})
    if len(groups) < 2 or len(dataset.activities) < 2:
        raise ValueError("Need at least two recordings and two activities to evaluate.")
    jobs = jobs or max(1, (os.cpu_count() or 2) * 2 // 3)
    tests = {g: [(s.name, s.activity, w) for s, w in zip(dataset.sessions, dataset.plain)
                 if s.group == g] for g in groups}
    results = {}
    for name in names:
        prepared = dataset.prepared(name)
        folds = joblib.Parallel(n_jobs=jobs, batch_size=1)(
            joblib.delayed(_fold)(name, prepared, dataset.labels, dataset.owner, g, tests[g])
            for g in groups)
        results[name] = summarise(dataset, [r for fold in folds for r in fold])
    return results


def summarise(dataset, results):
    if not results:
        raise ValueError("No activity has two recordings, so none can be tested. Record more.")
    truth = np.concatenate([[activity] * len(p) for _, activity, p, _ in results])
    predicted = np.concatenate([p for _, _, p, _ in results])
    confident = np.concatenate([c for *_, c in results]) >= MIN_CONFIDENCE
    labels = dataset.activities
    tested = sorted(set(truth))
    precision, recall, _, support = precision_recall_fscore_support(
        truth, predicted, labels=tested, average=None, zero_division=0)
    right = predicted == truth
    return {
        "accuracy": float(right.mean()),
        "macro_f1": float(f1_score(truth, predicted, labels=tested, average="macro")),
        "confident_share": float(confident.mean()),
        "confident_accuracy": float(right[confident].mean()) if confident.any() else None,
        "windows": len(truth),
        "per_activity": {a: {"precision": float(p), "recall": float(r), "windows": int(n)}
                         for a, p, r, n in zip(tested, precision, recall, support)},
        "per_recording": {name: {"activity": activity, "windows": len(p),
                                 "accuracy": float((p == activity).mean())}
                          for name, activity, p, _ in results},
        "labels": labels,
        "confusion": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "untested": sorted(set(labels) - set(tested)),
    }


def train(dataset, name, metrics=None, path=MODEL_PATH):
    model = CANDIDATES[name]().fit(dataset.prepared(name), dataset.labels)
    bundle = {
        "format": FORMAT, "model": model, "kind": name,
        "familiarity": Familiarity().calibrate(dataset),
        "activities": [str(c) for c in model.classes_],
        "window": (features.WINDOW_SECONDS, features.RATE),
        "metrics": metrics, "trained": time.strftime("%Y-%m-%d %H:%M"),
        "recordings": len(dataset.sessions),
        "people": len({s.person for s in dataset.sessions if s.person != "unknown"}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return bundle


def load_model(path=MODEL_PATH):
    """Load a trained bundle. Only open files you trust: joblib can run code."""
    if not Path(path).exists():
        raise FileNotFoundError(f"No model at {path}. Run: python -m har train")
    with warnings.catch_warnings():
        # A model saved by another scikit-learn version may misbehave silently.
        warnings.filterwarnings("error", message=".*unpickle estimator.*")
        try:
            bundle = joblib.load(path)
        except Warning as e:
            raise RuntimeError(f"{path} was made by another scikit-learn version. "
                               "Run: python -m har train") from e
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT or \
            tuple(bundle["window"]) != (features.WINDOW_SECONDS, features.RATE):
        raise RuntimeError(f"{path} does not match this code. Run: python -m har train")
    return bundle
