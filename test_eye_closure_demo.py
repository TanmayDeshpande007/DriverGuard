import unittest
import numpy as np
import pandas as pd

from eye_closure_demo import eye_aspect_ratio
from driverguard_app import DriverMonitorState, compute_window_features
from drowsiness_alert import should_alert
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


class AlertTimingTests(unittest.TestCase):
    def test_alert_requires_sustained_closure_or_perclos(self):
        self.assertFalse(should_alert(1.9, 0.2, 2.0, 0.4))
        self.assertTrue(should_alert(2.0, 0.2, 2.0, 0.4))
        self.assertFalse(should_alert(0.5, 0.4, 2.0, 0.4, perclos_ready=False))
        self.assertTrue(should_alert(0.5, 0.4, 2.0, 0.4, perclos_ready=True))


class DriverGuardAppTests(unittest.TestCase):
    def test_compute_window_features_shape_and_values(self):
        features = compute_window_features(
            ear_history=[0.18, 0.19, 0.30, 0.31, 0.32],
            mar_history=[0.20, 0.22, 0.21, 0.20, 0.19],
            face_history=[True, True, True, True, True],
            ear_threshold=0.21,
        )
        self.assertIsNotNone(features)
        self.assertEqual(features.shape, (1, 10))
        self.assertAlmostEqual(features[0, 7], 1.0)  # face_fraction
        self.assertAlmostEqual(features[0, 8], 0.4)  # closed_fraction
        self.assertEqual(features[0, 9], 2.0)  # closed_run_max

    def test_monitor_gates_alert_by_vehicle_speed(self):
        monitor = DriverMonitorState(alert_seconds=1.0, min_vehicle_speed=20.0)
        # 1.2s of closed eyes while parked (0 km/h) -> standby, no active alert
        for step in range(4):
            ev = monitor.update(
                timestamp=step * 0.4,
                dt=0.4,
                face_detected=True,
                left_ear=0.15,
                right_ear=0.15,
                mar=0.20,
                vehicle_speed=0.0,
            )
        self.assertFalse(ev.alert_active)
        self.assertTrue(ev.vehicle_standby)

        # Same state at 60 km/h -> alert fires
        ev_moving = monitor.update(
            timestamp=1.6,
            dt=0.4,
            face_detected=True,
            left_ear=0.15,
            right_ear=0.15,
            mar=0.20,
            vehicle_speed=60.0,
        )
        self.assertTrue(ev_moving.alert_active)
        self.assertTrue(ev_moving.alert_triggered)


if __name__ == "__main__":
    unittest.main()
