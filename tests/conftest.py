import numpy as np
import pytest

from har.data import Session
from har.skeleton import NAMES

STANDING = {
    "nose": (.50, .15), "left_eye": (.51, .14), "right_eye": (.49, .14),
    "left_shoulder": (.55, .25), "right_shoulder": (.45, .25),
    "left_elbow": (.57, .37), "right_elbow": (.43, .37),
    "left_wrist": (.58, .48), "right_wrist": (.42, .48),
    "left_hip": (.53, .50), "right_hip": (.47, .50),
    "left_knee": (.53, .68), "right_knee": (.47, .68),
    "left_ankle": (.53, .86), "right_ankle": (.47, .86),
}


def make_pose(activity="standing", t=0.0, shift=0.0):
    pose = np.array([(*STANDING[n], 1.0) for n in NAMES])
    if activity == "walking":
        swing = .08 * np.sin(2 * np.pi * .9 * t)
        for name, amount in [("left_ankle", 1), ("right_ankle", -1), ("left_knee", .5), ("right_knee", -.5)]:
            pose[NAMES.index(name), 0] += amount * swing
        pose[:, 0] += .1 * np.sin(t)
    pose[:, 0] += shift
    return pose


def make_session(activity="standing", seconds=10.0, fps=25.0, name=None, shift=0.0, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    times = np.arange(0, seconds, 1 / fps)
    poses = np.array([make_pose(activity, t, shift) for t in times])
    poses[..., :2] += rng.normal(0, .001, poses[..., :2].shape)
    return Session(name or f"{activity}-{seed}", activity, poses, times, 4 / 3, **kwargs)


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    from har.training import Dataset, train

    sessions = [make_session(a, 20, seed=i) for i in range(2) for a in ("standing", "walking")]
    return train(Dataset(sessions), "logistic-regression",
                 path=tmp_path_factory.mktemp("model") / "m.joblib")
