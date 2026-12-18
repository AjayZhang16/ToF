"""无需 GPU：PYTHONPATH=cuRobo python -m unittest demos.grasp.test_traj_index"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from demos.grasp.controller import GlobalFirstController
from planner_exec import JointTrajectory


class TrajIndexTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = GlobalFirstController("cpu", "", None)
        pos = np.linspace(0.0, 1.0, 11, dtype=np.float32).reshape(-1, 1)
        self.ctrl.global_traj = JointTrajectory(position=pos, dt=0.02, index=6)
        self.ctrl.current_js = SimpleNamespace(
            position=torch.tensor([[0.5]], dtype=torch.float32)
        )
        self.seen_index: list[int] = []

        def _check(traj):
            self.seen_index.append(int(traj.index))
            return False, 0.0

        self.ctrl._traj_checker = Mock()
        self.ctrl._traj_checker.remaining_collides.side_effect = _check

    def test_collision_check_restores_follow_index(self):
        blocked, cost = self.ctrl.remaining_global_blocked()
        self.assertFalse(blocked)
        self.assertEqual(cost, 0.0)
        self.assertEqual(self.ctrl.global_traj.index, 6)
        self.assertEqual(self.seen_index, [5])

    def test_replan_align_keeps_nearest_index(self):
        self.ctrl._align_global_traj_index()
        self.assertEqual(self.ctrl.global_traj.index, 5)
