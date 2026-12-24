"""Run with: python -m unittest test_motion_features"""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from motion_features import MotionTracker, add_motion_features, recording_ids


class MotionFeatureTests(unittest.TestCase):
    def rows(self, hip_xs):
        rows = np.zeros((len(hip_xs), 54))
        rows[:, 18] = rows[:, 20] = hip_xs
        return rows

    def test_moving_hips_have_velocity_and_still_hips_do_not(self):
        moving = add_motion_features(self.rows([0, .1, .2, .3]), [0] * 4)
        still = add_motion_features(self.rows([.5] * 4), [0] * 4)
        self.assertAlmostEqual(moving[-1, 54], 0.1)
        self.assertEqual(still[-1, 54], 0)

    def test_movement_does_not_span_recordings(self):
        recordings = recording_ids(["sit", "sit", "walk", "walk"])
        result = add_motion_features(self.rows([0, 0, .9, .9]), recordings)
        self.assertTrue((result[:, 54] == 0).all())

    def test_live_detection_matches_training(self):
        try:
            import activity_detection as live
        except ImportError as error:
            self.skipTest(f"live detection dependencies missing: {error}")
        pose = pd.read_csv("dataset.csv", nrows=50).iloc[:, :-1].to_numpy()
        expected = add_motion_features(pose, [0] * len(pose))
        tracker = MotionTracker()
        for row, want in zip(pose, expected):
            landmarks = [SimpleNamespace(x=0.0, y=0.0) for _ in range(33)]
            for i, index in enumerate(live.KEYPOINT_INDICES.values()):
                landmarks[index] = SimpleNamespace(x=row[2 * i], y=row[2 * i + 1])
            tracker.add_position((landmarks[23].x + landmarks[24].x) / 2,
                                 (landmarks[23].y + landmarks[24].y) / 2)
            got = live.extract_features_from_landmarks(
                landmarks, tracker.get_velocity(), tracker.get_movement_variance())
            np.testing.assert_allclose(got, want, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
