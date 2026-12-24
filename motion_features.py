"""Motion features shared by training and live detection.

Both must compute these the same way, or the model sees inputs at run time
that it never saw in training.
"""
import math

import numpy as np

MOTION_FEATURE_NAMES = ["velocity", "movement_var", "velocity_sq", "above_threshold"]
RESTING_VELOCITY = 0.02

# Columns of the 54 pose features holding the hips (keypoints 9 and 10, x then y)
LEFT_HIP_X, LEFT_HIP_Y, RIGHT_HIP_X, RIGHT_HIP_Y = 18, 19, 20, 21


class MotionTracker:
    """Hip movement over the last few frames."""

    def __init__(self, buffer_size=5):
        self.buffer_size = buffer_size
        self.hip_positions = []

    def add_position(self, hip_x, hip_y):
        self.hip_positions.append((hip_x, hip_y))
        if len(self.hip_positions) > self.buffer_size:
            self.hip_positions.pop(0)

    def _steps(self):
        return [math.dist(a, b) for a, b in zip(self.hip_positions, self.hip_positions[1:])]

    def get_velocity(self):
        """Mean distance moved per frame."""
        steps = self._steps()
        return float(np.mean(steps)) if steps else 0.0

    def get_movement_variance(self):
        """How uneven the movement is, normalised by its size."""
        steps = self._steps()
        if len(steps) < 2:
            return 0.0
        return float(np.var(steps) / (np.mean(steps) + 0.001))


def motion_feature_values(velocity, movement_var):
    return [velocity, movement_var, velocity ** 2, max(0.0, velocity - RESTING_VELOCITY)]


def recording_ids(labels):
    """Number each unbroken run of one label. Rows are saved in capture order."""
    labels = np.asarray(labels)
    return np.cumsum(np.r_[False, labels[1:] != labels[:-1]])


def add_motion_features(pose_features, recordings):
    """Append 4 motion features to (n, 54) pose rows that are in capture order.

    The tracker restarts for each recording so movement never spans two of them.
    """
    pose_features = np.asarray(pose_features, dtype=float)
    if pose_features.shape[1] != 54:
        raise ValueError(f"Expected 54 pose features, got {pose_features.shape[1]}")

    rows, tracker, previous = [], None, None
    for row, recording in zip(pose_features, recordings):
        if recording != previous:
            tracker, previous = MotionTracker(), recording
        tracker.add_position((row[LEFT_HIP_X] + row[RIGHT_HIP_X]) / 2,
                             (row[LEFT_HIP_Y] + row[RIGHT_HIP_Y]) / 2)
        rows.append(motion_feature_values(tracker.get_velocity(),
                                          tracker.get_movement_variance()))
    return np.hstack([pose_features, np.array(rows)])
