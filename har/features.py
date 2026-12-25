"""From keypoints to model input. Training and live detection both use this file.

A window is WINDOW_SECONDS of movement resampled to a fixed RATE, so a slow
camera and a fast one give the model the same thing.
"""

import math

import numpy as np

from .skeleton import ANKLES, HIPS, JOINTS, MIRROR, SHOULDERS, body_visible

WINDOW_SECONDS = 2.0
RATE = 15
STEPS = int(WINDOW_SECONDS * RATE)
MAX_GAP = 0.5            # seconds without a pose before history is discarded
SMOOTHING_SECONDS = 0.033  # matches the smoothing baked into the legacy data
MIN_VISIBLE = 0.7        # share of a window's frames that must show the body


class Smoother:
    """Exponential smoothing by elapsed time, so it acts the same at any frame rate."""

    def __init__(self):
        self.value = self.time = None

    def step(self, keypoints, t):
        keypoints = np.array(keypoints, dtype=float)
        if self.value is not None and 0 < t - self.time <= MAX_GAP:
            alpha = 1 - math.exp(-(t - self.time) / SMOOTHING_SECONDS)
            keypoints[:, :2] = alpha * keypoints[:, :2] + (1 - alpha) * self.value[:, :2]
        self.value, self.time = keypoints, t
        return keypoints


def smooth_session(session):
    if session.smoothed:
        return session.keypoints
    smoother = Smoother()
    return np.array([smoother.step(k, t) for k, t in zip(session.keypoints, session.times)])


def window_at(times, keypoints, aspect, end, seconds=WINDOW_SECONDS):
    """The window ending at `end`: (STEPS, 15, 2) in units of picture height.

    None if there is not enough unbroken history or the body is not visible.
    """
    a = np.searchsorted(times, end - seconds, side="right") - 1
    b = np.searchsorted(times, end, side="right")
    if a < 0 or b - a < 5 or end - times[b - 1] > MAX_GAP:
        return None
    t, k = times[a:b], keypoints[a:b]
    if np.diff(t).max() > MAX_GAP or body_visible(k).mean() < MIN_VISIBLE:
        return None
    grid = np.linspace(end - seconds, end, STEPS)
    right = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    w = np.clip((grid - t[right - 1]) / (t[right] - t[right - 1]), 0, 1)[:, None, None]
    return ((1 - w) * k[right - 1, :, :2] + w * k[right, :, :2]) * [aspect, 1.0]


def session_windows(session, hop=0.4, speed=1.0):
    """All usable windows of a recording, and how many were possible."""
    keypoints, seconds = smooth_session(session), WINDOW_SECONDS * speed
    if not len(session.times):
        return np.empty((0, STEPS, len(MIRROR), 2)), 0
    ends = np.arange(session.times[0] + seconds, session.times[-1] + 1e-9, hop)
    windows = [window_at(session.times, keypoints, session.aspect, e, seconds) for e in ends]
    usable = [w for w in windows if w is not None]
    shape = (0, STEPS, keypoints.shape[1], 2)
    return (np.array(usable) if usable else np.empty(shape)), len(ends)


def mirror(windows):
    return windows[..., MIRROR, :] * [-1.0, 1.0]


def rotate(windows, radians):
    """Tilt each window, as if the camera were not level."""
    c, s = np.cos(radians), np.sin(radians)
    turn = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return np.einsum("nij,ntkj->ntki", turn, windows)


def _normalise(windows):
    """Centre on the hips and scale by torso length: position and distance drop out."""
    hips = windows[:, :, HIPS].mean(2)
    torso = np.linalg.norm(windows[:, :, SHOULDERS].mean(2) - hips, axis=-1)
    scale = np.maximum(np.median(torso, axis=1), 1e-3)[:, None, None]
    body = (windows - hips[:, :, None]) / scale[..., None]
    return body, np.diff(windows, axis=1) / scale[..., None] * RATE, hips / scale


def summary_features(windows):
    """(n, STEPS, 15, 2) -> (n, features): pose, movement and joint angles."""
    windows = np.asarray(windows, dtype=float)
    n = len(windows)
    body, velocity, hips = _normalise(windows)
    angles = []
    for a, b, c in JOINTS:
        u, v = body[:, :, a] - body[:, :, b], body[:, :, c] - body[:, :, b]
        cosine = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
        angles.append(np.arccos(np.clip(cosine, -1, 1)))
    angles = np.stack(angles, -1)
    up = body[:, :, SHOULDERS].mean(2)
    tilt = np.arctan2(np.abs(up[..., 0]), -up[..., 1])
    stride = body[:, :, ANKLES[0]] - body[:, :, ANKLES[1]]
    return np.concatenate([
        np.median(body, axis=1).reshape(n, -1),
        body.std(1).reshape(n, -1),
        np.abs(velocity).mean(1).reshape(n, -1),
        np.ptp(hips, axis=1),
        angles.mean(1), angles.std(1),
        tilt.mean(1)[:, None], tilt.std(1)[:, None],
        stride.mean(1), stride.std(1),
    ], axis=1)


def sequence_features(windows):
    """(n, STEPS, 15, 2) -> (n, channels, STEPS) for the neural network."""
    windows = np.asarray(windows, dtype=float)
    n = len(windows)
    body, velocity, _ = _normalise(windows)
    velocity = np.concatenate([velocity[:, :1], velocity], axis=1)
    channels = np.concatenate([body.reshape(n, STEPS, -1), velocity.reshape(n, STEPS, -1)], axis=2)
    return np.clip(channels, -10, 10).transpose(0, 2, 1).astype(np.float32)
