"""无需 GPU：PYTHONPATH=cuRobo:cuRobo/lib python -m unittest demos.grasp.test_pose_weight"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from demos.grasp.controller import GlobalFirstController


class PoseWeightTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = GlobalFirstController("cpu", "", None)
        self.pose = torch.tensor([5000.0, 8000.0])
        self.scene = torch.tensor([10000.0])
        self.act = torch.tensor([0.03])
        pose_cost = SimpleNamespace(
            _weight=self.pose, config=SimpleNamespace(weight=self.pose)
        )
        scene_cost = SimpleNamespace(
            _weight=self.scene,
            config=SimpleNamespace(weight=self.scene, activation_distance=self.act),
        )
        rollout = Mock()

        def _costs(name):
            if name == "tool_pose":
                return [pose_cost]
            if name == "scene_collision":
                return [scene_cost]
            return []

        rollout.get_cost_component_by_name.side_effect = _costs
        self.ctrl.mpc = Mock()
        self.ctrl.mpc.core.optimizer_rollouts = [rollout]
        self.ctrl.mpc.tool_frames = ["right_tcp"]
        self.ctrl.mpc.device_cfg = None
        self.ctrl.mpc.update_tool_pose_criteria = Mock()
        self.ctrl._capture_mpc_weights()

    def test_move_weights_stay_on_grasp_set(self):
        self.assertTrue(self.ctrl._pose_weight_ready)
        self.ctrl._apply_mpc_weights(hold=False)
        self.assertEqual(self.pose.tolist(), [5000.0, 8000.0])
        self.assertEqual(float(self.scene.item()), 10000.0)
        self.assertAlmostEqual(float(self.act.item()), 0.03)

    def test_hold_switches_to_nullspace_locked_orientation(self):
        self.ctrl._apply_mpc_weights(hold=True)
        self.assertEqual(self.pose.tolist(), [200000.0, 8000.0])
        self.assertEqual(float(self.scene.item()), 1000.0)
        self.assertAlmostEqual(float(self.act.item()), 0.08)
        self.ctrl.mpc.update_tool_pose_criteria.assert_called()

        self.ctrl._apply_mpc_weights(hold=False)
        self.assertEqual(self.pose.tolist(), [5000.0, 8000.0])
        self.assertEqual(float(self.scene.item()), 10000.0)
        self.assertAlmostEqual(float(self.act.item()), 0.03)
