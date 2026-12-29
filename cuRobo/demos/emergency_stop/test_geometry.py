import unittest

import numpy as np

from demos.emergency_stop.geometry import BlockConfirm, point_ahead_on_path


class PointAheadTest(unittest.TestCase):
    def test_straight_line(self):
        path = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
        p = point_ahead_on_path(path, 0.25)
        np.testing.assert_allclose(p, [0.25, 0, 0], atol=1e-9)

    def test_across_segments(self):
        path = np.array([[0, 0, 0], [0.2, 0, 0], [0.2, 0.4, 0]], dtype=float)
        p = point_ahead_on_path(path, 0.3)
        np.testing.assert_allclose(p, [0.2, 0.1, 0], atol=1e-9)

    def test_short_path_clamped(self):
        path = np.array([[0, 0, 0], [0.1, 0, 0]], dtype=float)
        p = point_ahead_on_path(path, 0.5, max_frac=0.7)
        np.testing.assert_allclose(p, [0.07, 0, 0], atol=1e-9)

    def test_degenerate(self):
        self.assertIsNone(point_ahead_on_path(np.zeros((1, 3)), 0.2))
        self.assertIsNone(point_ahead_on_path(np.zeros((3, 3)), 0.2))


class BlockConfirmTest(unittest.TestCase):
    def test_needs_consecutive(self):
        c = BlockConfirm(0.03, 2)
        self.assertFalse(c.update(0.05))
        self.assertFalse(c.update(0.01))  # 中断，清零
        self.assertFalse(c.update(0.05))
        self.assertTrue(c.update(0.05))

    def test_reset(self):
        c = BlockConfirm(0.03, 2)
        c.update(0.05)
        c.reset()
        self.assertFalse(c.update(0.05))


if __name__ == "__main__":
    unittest.main()
