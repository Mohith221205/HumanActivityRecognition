"""Recordings: one continuous take of one person doing one activity."""

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .skeleton import LANDMARK_IDS, N_KEYPOINTS

ROOT = Path(__file__).resolve().parent.parent
SESSIONS_DIR = ROOT / "data" / "sessions"
UNKNOWN = "unknown"

# The first version of this project stored neither frame rate nor picture shape.
# 640x480 was its default. Walking cadence suggests 18-33 fps, so 25 is a middle
# guess and training varies the playback speed to avoid relying on it.
LEGACY_FPS = 25.0
LEGACY_ASPECT = 640 / 480
# dataset_multiclass.csv is left out. In 90% of it the legs are out of the picture,
# and in the rest, labelled "walking", the person mostly stands still: hips move 0.2
# torso lengths in 2 s, against 1.7-2.2 in the other walking recordings.
LEGACY_FILES = ("dataset.csv", "dataset_nowalking.csv")


@dataclass
class Session:
    name: str
    activity: str
    keypoints: np.ndarray  # (frames, 15, 3): x and y as fractions of the picture, visibility
    times: np.ndarray      # (frames,) seconds
    aspect: float          # picture width / height
    person: str = UNKNOWN
    smoothed: bool = False  # legacy files were smoothed while recording

    @property
    def group(self):
        """What must stay together when splitting data into train and test."""
        return self.name if self.person == UNKNOWN else f"person:{self.person}"

    @property
    def seconds(self):
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def save_session(session, folder=SESSIONS_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{session.name}.npz"
    # "xb" refuses to overwrite an earlier recording.
    with open(path, "xb") as f:
        np.savez_compressed(
            f, keypoints=session.keypoints.astype(np.float32), times=session.times,
            aspect=session.aspect, activity=session.activity, person=session.person,
        )
    return path


def new_session_name(activity, person):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{slug(person) or UNKNOWN}_{slug(activity)}"


def load_session(path):
    with np.load(path, allow_pickle=False) as f:
        return Session(
            name=Path(path).stem, activity=str(f["activity"]), person=str(f["person"]),
            keypoints=f["keypoints"].astype(float), times=f["times"].astype(float),
            aspect=float(f["aspect"]),
        )


def load_legacy(path):
    """Read a CSV from version 1. Rows are in capture order, label last.

    55 columns: 15 keypoints as x, y, then derived features (ignored).
    67 columns: all 33 MediaPipe landmarks as x, y. Some have no header row.
    """
    path = Path(path)
    first = path.open(encoding="utf-8").readline().split(",")[0]
    has_header = not re.fullmatch(r"-?\d*\.?\d+(e-?\d+)?", first.strip())
    table = pd.read_csv(path, header=0 if has_header else None)
    labels = table.iloc[:, -1].astype(str).to_numpy()
    values = table.iloc[:, :-1].to_numpy(float)
    if values.shape[1] == 54:
        xy = values[:, :2 * N_KEYPOINTS].reshape(-1, N_KEYPOINTS, 2)
    elif values.shape[1] == 66:
        xy = values.reshape(-1, 33, 2)[:, LANDMARK_IDS]
    else:
        raise ValueError(f"{path.name}: expected 54 or 66 feature columns, got {values.shape[1]}")
    # Visibility was not stored; body_visible still checks the picture bounds.
    keypoints = np.concatenate([xy, np.ones((*xy.shape[:2], 1))], axis=2)

    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    sessions = []
    for i, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(labels)])):
        sessions.append(Session(
            name=f"{path.stem}-{i:02d}-{slug(labels[a])}", activity=labels[a],
            keypoints=keypoints[a:b], times=np.arange(b - a) / LEGACY_FPS,
            aspect=LEGACY_ASPECT, smoothed=True,
        ))
    return sessions


def load_all(root=ROOT, legacy=LEGACY_FILES):
    """Every recording: version 1 CSVs, then data/sessions."""
    root = Path(root)
    sessions = []
    for name in legacy:
        if (root / name).exists():
            sessions += load_legacy(root / name)
    for path in sorted((root / "data" / "sessions").glob("*.npz")):
        sessions.append(load_session(path))
    return sessions
