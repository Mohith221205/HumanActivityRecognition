"""The 15 body keypoints everything else is built on."""

import numpy as np

# name -> MediaPipe pose landmark index. The order is the order in every array.
LANDMARKS = {
    "nose": 0, "left_eye": 2, "right_eye": 5,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}
NAMES = list(LANDMARKS)
LANDMARK_IDS = list(LANDMARKS.values())
N_KEYPOINTS = len(NAMES)
_I = {name: i for i, name in enumerate(NAMES)}

SHOULDERS = [_I["left_shoulder"], _I["right_shoulder"]]
HIPS = [_I["left_hip"], _I["right_hip"]]
LEFT_LEG = [_I["left_knee"], _I["left_ankle"]]
RIGHT_LEG = [_I["right_knee"], _I["right_ankle"]]
ANKLES = [_I["left_ankle"], _I["right_ankle"]]

# Index that swaps left and right, for mirroring a pose.
MIRROR = [_I[n.replace("left", "?").replace("right", "left").replace("?", "right")] for n in NAMES]

BONES = [(_I[a], _I[b]) for a, b in [
    ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]]

# (a, b, c): the angle at b.
JOINTS = [(_I[a], _I[b], _I[c]) for a, b, c in [
    ("left_shoulder", "left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip", "left_knee"),
    ("right_shoulder", "right_hip", "right_knee"),
    ("left_hip", "left_knee", "left_ankle"),
    ("right_hip", "right_knee", "right_ankle"),
]]

MIN_VISIBILITY = 0.5


def body_visible(keypoints):
    """Can each frame be judged? (..., 15, 3) of x, y, visibility -> (...) bool.

    Needs the torso and at least one whole leg inside the picture. One leg is
    enough because the far leg is hidden when someone is side-on.
    """
    keypoints = np.asarray(keypoints)
    xy, visibility = keypoints[..., :2], keypoints[..., 2]
    seen = ((xy >= 0) & (xy <= 1)).all(-1) & (visibility >= MIN_VISIBILITY)
    torso = seen[..., SHOULDERS + HIPS].all(-1)
    return torso & (seen[..., LEFT_LEG].all(-1) | seen[..., RIGHT_LEG].all(-1))
