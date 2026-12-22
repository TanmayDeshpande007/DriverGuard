import unittest

from eye_closure_demo import eye_aspect_ratio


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


if __name__ == "__main__":
    unittest.main()
