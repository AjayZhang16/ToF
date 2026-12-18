"""无需 GPU：PYTHONPATH=cuRobo/lib python -m unittest test_hand_filter"""

import unittest
from types import SimpleNamespace

import numpy as np

from obstacles import filter_cuboids_near_bodies


class HandCuboidFilterTest(unittest.TestCase):
    def test_keeps_large_obstacle_near_hand(self):
        data = SimpleNamespace(xpos=np.array([[0.0, 0.0, 0.0]], dtype=np.float64))
        wall = SimpleNamespace(
            pose=[0.04, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dims=[0.40, 0.30, 0.04],
        )
        speck = SimpleNamespace(
            pose=[0.03, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dims=[0.03, 0.03, 0.03],
        )
        kept = filter_cuboids_near_bodies(
            [wall, speck], data, [0], 0.06, max_drop_dim=0.10
        )
        self.assertEqual(kept, [wall])

    def test_cup_filter_still_drops_nearby_cup(self):
        data = SimpleNamespace(xpos=np.array([[0.0, 0.0, 0.0]], dtype=np.float64))
        cup = SimpleNamespace(
            pose=[0.04, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dims=[0.08, 0.08, 0.12],
        )
        kept = filter_cuboids_near_bodies([cup], data, [0], 0.10)
        self.assertEqual(kept, [])


if __name__ == "__main__":
    unittest.main()
