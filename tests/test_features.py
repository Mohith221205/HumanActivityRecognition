import numpy as np
import pytest
from conftest import make_pose, make_session

from har import features
from har.skeleton import MIRROR, NAMES, body_visible


def windows(**kwargs):
    return features.session_windows(make_session(**kwargs))[0]


def test_features_ignore_position_distance_and_picture_shape():
    base = windows(activity="walking")
    moved = base * 0.5 + [0.3, 0.1]
    np.testing.assert_allclose(features.summary_features(base), features.summary_features(moved), atol=1e-6)
    np.testing.assert_allclose(features.sequence_features(base), features.sequence_features(moved), atol=1e-4)


def test_features_barely_depend_on_frame_rate():
    slow, fast = (features.session_windows(make_session("walking", fps=f))[0] for f in (15, 30))
    n = min(len(slow), len(fast))
    a, b = (features.summary_features(w[:n]) for w in (slow, fast))
    moving = features.summary_features(windows(activity="standing"))[:n]
    assert np.abs(a - b).mean() < 0.1 * np.abs(a - moving).mean()


def test_mirror_swaps_sides_and_undoes_itself():
    w = windows()
    left, right = NAMES.index("left_knee"), NAMES.index("right_knee")
    assert MIRROR[left] == right
    np.testing.assert_allclose(features.mirror(w)[:, :, left, 0], -w[:, :, right, 0])
    np.testing.assert_allclose(features.mirror(features.mirror(w)), w)


def test_rotation_turns_an_upright_body_sideways():
    w = windows()
    turned = features.rotate(w, np.full(len(w), np.pi / 2))
    tilt = -2 * 1 - 4  # columns from the end: tilt mean, tilt std, stride mean x2, stride std x2
    assert features.summary_features(w)[0, tilt] < 0.1
    assert features.summary_features(turned)[0, tilt] == pytest.approx(np.pi / 2, abs=0.1)


@pytest.mark.parametrize("hidden, visible", [
    ([], True), (["left_ankle"], True), (["left_ankle", "right_ankle"], False), (["left_hip"], False),
])
def test_body_needs_torso_and_one_whole_leg(hidden, visible):
    pose = make_pose()
    for name in hidden:
        pose[NAMES.index(name), 2] = 0.1
    assert body_visible(pose) == visible


def test_body_outside_the_picture_is_not_visible():
    pose = make_pose()
    pose[:, 1] += 0.3  # feet below the bottom edge
    assert not body_visible(pose)


def test_no_window_across_a_gap_or_without_enough_history():
    s = make_session(seconds=6)
    keep = (s.times < 2.5) | (s.times > 3.5)
    t, k = s.times[keep], s.keypoints[keep]
    assert features.window_at(t, k, s.aspect, 1.0) is None
    assert features.window_at(t, k, s.aspect, 2.4) is not None
    assert features.window_at(t, k, s.aspect, 4.5) is None
    assert features.window_at(t, k, s.aspect, 5.8) is not None
