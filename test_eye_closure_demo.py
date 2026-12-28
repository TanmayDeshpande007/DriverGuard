import unittest
import numpy as np
import pandas as pd

from eye_closure_demo import eye_aspect_ratio
from train_facial_features import create_windows, longest_true_run


class EyeAspectRatioTests(unittest.TestCase):
    def test_open_eye_has_a_higher_ratio_than_closed_eye(self):
        open_eye = [
            (0.0, 0.0),
            (1.0, -1.0),
            (3.0, -1.0),
            (4.0, 0.0),
            (3.0, 1.0),
            (1.0, 1.0),
        ]
        closed_eye = [
            (0.0, 0.0),
            (1.0, -0.2),
            (3.0, -0.2),
            (4.0, 0.0),
            (3.0, 0.2),
            (1.0, 0.2),
        ]

        self.assertGreater(eye_aspect_ratio(open_eye), eye_aspect_ratio(closed_eye))

    def test_rejects_wrong_number_of_points(self):
        with self.assertRaises(ValueError):
            eye_aspect_ratio([(0.0, 0.0)] * 5)

    def test_rejects_eye_with_zero_width(self):
        points = [(1.0, 1.0)] * 6
        with self.assertRaises(ValueError):
            eye_aspect_ratio(points)

    def test_longest_true_run(self):
        values = np.array([True, True, False, True, True, True, False])
        self.assertEqual(longest_true_run(values), 3)

    def test_create_windows_preserves_subject_label_and_features(self):
        frame_data = pd.DataFrame(
            {
                "timestamp": list(range(30)),
                "participant_id": ["person01"] * 30,
                "label": ["alert"] * 30,
                "left_ear": [0.30] * 30,
                "right_ear": [0.31] * 30,
                "mouth_aspect_ratio": [0.20] * 30,
                "face_detected": [1] * 30,
            }
        )
        features, labels, participants = create_windows(
            frame_data, window_size=30, ear_threshold=0.21
        )
        self.assertEqual(features.shape, (1, 10))
        self.assertEqual(labels.tolist(), ["alert"])
        self.assertEqual(participants.tolist(), ["person01"])


if __name__ == "__main__":
    unittest.main()
