"""无需 GPU：PYTHONPATH=cuRobo python -m unittest demos.nullspace_MPC.test_controller"""

import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from demos.nullspace_MPC.controller import MpcNullspaceAlgorithm, NullspaceHoldController


class BufferTest(unittest.TestCase):
    def setUp(self):
        self.algo = Mock()
        self.ctrl = NullspaceHoldController(algorithm=self.algo)
        self.addCleanup(self.ctrl.close)

    def start(self, q):
        self.ctrl.start(np.array([q]), np.zeros(3), np.array([1, 0, 0, 0]))

    def test_slow_prefetch_does_not_block_or_overwrite(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)
        starts = []

        def solve(q, **kwargs):
            starts.append(q.item())
            if q.item() == 4:
                entered.set()
                self.assertTrue(release.wait(3))
            return q + np.arange(1, 5)[:, None], "ok"

        self.algo.plan_batch.side_effect = solve
        self.start(0)
        self.ctrl._pending.result(timeout=3)
        q, _ = self.ctrl.step(np.zeros(1))
        self.assertTrue(entered.wait(3))
        self.assertEqual(starts, [0, 4])
        for i in range(1, 5):
            self.assertEqual(q.item(), i)
            q, _ = self.ctrl.step(q)
        self.assertIsNone(q)
        release.set()
        self.ctrl._pending.result(timeout=3)
        q, _ = self.ctrl.step(np.array([4]))
        self.assertEqual(q.item(), 5)

    def test_restart_discards_old_commands_and_finished_prefetch(self):
        self.algo.plan_batch.side_effect = lambda q, **kw: (q + np.arange(1, 5)[:, None], "ok")
        for start in (0, 100):
            self.start(start)
            self.ctrl._pending.result(timeout=3)
            q, _ = self.ctrl.step(np.array([start]))
            self.assertEqual(q.item(), start + 1)
            self.ctrl._pending.result(timeout=3)
        self.ctrl.stop()
        self.assertIsNone(self.ctrl.step(q)[0])

    def test_rejected_batches_do_not_stop_planning(self):
        self.algo.plan_batch.side_effect = [(None, "retry")] * 8 + [(np.ones((4, 1)), "ok")]
        self.start(0)
        for i in range(9):
            self.ctrl._pending.result(timeout=3)
            q, _ = self.ctrl.step(np.zeros(1))
            self.assertEqual(q is None, i < 8)
        self.assertEqual(self.ctrl._step_i, 1)

    def test_sync_executes_one_command_without_prefetch(self):
        starts = []

        def solve(q, **kwargs):
            starts.append(float(q.item()))
            return q + np.arange(1, 5)[:, None], "ok"

        self.algo.plan_batch.side_effect = solve
        self.start(0)
        self.ctrl._pending.result(timeout=3)
        q, _ = self.ctrl.step(np.zeros(1), sync=True)
        self.assertEqual(q.item(), 1)
        self.assertFalse(self.ctrl._commands)
        self.assertIsNone(self.ctrl._pending)
        q, _ = self.ctrl.step(np.array([1.0]), scene_cuboids=[], sync=True)
        self.assertEqual(q.item(), 2)
        self.assertEqual(starts, [0.0, 1.0])
        self.assertFalse(self.ctrl._commands)
        self.assertIsNone(self.ctrl._pending)


class OptimizerConfigTest(unittest.TestCase):
    def test_only_optimizer_weights_are_scaled_once_and_restored(self):
        algo = MpcNullspaceAlgorithm("cpu", "", None)
        pose = SimpleNamespace(weight=torch.tensor([5000., 200.]))
        scene = SimpleNamespace(
            weight=torch.tensor([10000.]), use_sweep=True,
            use_sweep_kernel=True, use_speed_metric=True,
        )
        cfg = SimpleNamespace(
            cost_cfg=SimpleNamespace(tool_pose_cfg=pose),
            constraint_cfg=SimpleNamespace(scene_collision_cfg=scene),
        )
        algo._configure_optimizer([cfg, cfg])
        self.assertFalse(scene.use_sweep or scene.use_sweep_kernel or scene.use_speed_metric)
        self.assertEqual(scene.weight.item(), 1000)
        self.assertEqual(pose.weight.tolist(), [200000, 8000])

        def rollout(config):
            ro = Mock()
            terms = {
                name: [SimpleNamespace(_weight=c.weight.clone(), config=c)]
                for name, c in config.items()
            }
            ro.get_cost_component_by_name.side_effect = lambda name: terms.get(name, [])
            return ro

        metrics = rollout({"tool_pose": SimpleNamespace(weight=torch.ones(2))})
        opts = [rollout({"tool_pose": pose, "scene_collision": scene}) for _ in range(2)]
        algo.mpc = Mock()
        algo.mpc.core.optimizer_rollouts = opts
        algo.mpc.get_all_rollout_instances.return_value = [metrics, *opts]
        algo._set_tool_pose_criteria = Mock()
        algo._capture_weight_bases()
        self.assertEqual(len(algo._w_live["tool_pose"]), 3)  # 两个实例，共享配置
        for fixed in (False, True, False, True):
            algo.fix_orientation = fixed
            algo._apply_orientation_mode()
            algo._apply_weight_mode(emergency=True)
            self.assertEqual(scene.weight.item(), 50)
            algo._apply_weight_mode(emergency=False)
            self.assertEqual(scene.weight.item(), 1000)
            for ro in opts:
                w = ro.get_cost_component_by_name("tool_pose")[0]._weight
                self.assertEqual(w.tolist(), [200000, 8000 if fixed else 0])
                torch.testing.assert_close(w, pose.weight)
            self.assertEqual(metrics.get_cost_component_by_name("tool_pose")[0]._weight.tolist(), [1, 1])


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.algo = MpcNullspaceAlgorithm("cpu", "", None)
        self.algo.mpc = Mock()
        self.algo.mpc.trajectory_execution_manager.command_start_idx = 4
        self.algo._make_js = lambda q, velocity=None, acceleration=None: SimpleNamespace(
            position=q, velocity=velocity, acceleration=acceleration
        )

    def test_four_future_steps_are_independent_of_solver_buffers(self):
        data = torch.arange(10, dtype=torch.float32).view(1, 10, 1)
        js = SimpleNamespace(position=data, velocity=data / 10, acceleration=data.clone())
        result = SimpleNamespace(robot_state_sequence=SimpleNamespace(joint_state=js))
        self.algo.current_js = SimpleNamespace(position=data[:, 4].clone())
        batch, terminal = self.algo._future_commands(result)
        data.zero_()
        js.velocity.zero_()
        js.acceleration.zero_()
        np.testing.assert_array_equal(batch[:, 0], [5, 6, 7, 8])
        self.assertAlmostEqual(terminal.velocity.item(), 0.8)
        self.assertEqual(terminal.acceleration.item(), 8)

    def test_moving_spline_boundary(self):
        q, v, a = (torch.tensor([[x]]) for x in (0.7, 0.45, -0.8))
        self.algo.current_js = self.algo._make_js(q, v, a)
        start = self.algo._spline_start()
        t = 4 * self.algo.opt_dt
        torch.testing.assert_close(start.position + start.velocity * t + a * t**2 / 2, q)
        torch.testing.assert_close(start.velocity + a * t, v)

    def test_interframe_checks_start_to_first_command_and_last_interval(self):
        start = np.zeros(1, np.float32)
        batch = np.arange(1, 5, dtype=np.float32)[:, None] * .02
        self.algo.soft_dq = .08
        for center in (.01, .07):
            self.algo._scene_penetrations = lambda q: np.maximum(.002 - abs(q - center), 0)
            self.assertFalse(self.algo._check_interframe(start, batch))
        self.algo._scene_penetrations = Mock(return_value=np.zeros((33, 2)))
        self.assertTrue(self.algo._check_interframe(start, batch))
        self.assertTrue(self.algo._check_interframe(start, batch * 4))
        self.assertEqual(self.algo._scene_penetrations.call_args_list[0].args[0].shape, (33, 1))
        samples = self.algo._scene_penetrations.call_args.args[0]
        np.testing.assert_allclose(samples[:, 0], np.linspace(0, .32, 33), atol=1e-7)

    def test_interframe_allows_retreat_but_not_new_or_deeper_penetration(self):
        for depths, ok in [
            ([[.01, 0], [.005, 0], [0, 0]], True),
            ([[.01, 0], [.005, .001]], False),
            ([[.01, 0], [0, 0], [.001, 0]], False),
            ([[0, 0], [0, np.nan]], False),
        ]:
            self.algo._scene_penetrations = Mock(return_value=np.array(depths))
            self.assertEqual(
                self.algo._check_interframe(np.zeros(1), np.zeros((4, 1))), ok
            )

    def test_interframe_rejection_never_retries_with_reduced_collision_weights(self):
        self.algo.servo = Mock()
        self.algo._goal_ok = True
        self.algo.cost_log_every = 0
        q = np.zeros(1, np.float32)
        self.algo.current_js = self.algo._make_js(q, q, q)
        batch = np.full((4, 1), .02, np.float32)
        self.algo._future_commands = Mock(return_value=(batch, self.algo.current_js))
        self.algo._horizon_tcp_errors = Mock(return_value=(np.zeros(4), None))
        self.algo._scene_penetrations = lambda x: np.maximum(.002 - abs(x - .01), 0)
        cmd, detail = self.algo.plan_batch(q)
        self.assertIsNone(cmd)
        self.assertIn("interframe_collision", detail)
        self.algo.mpc.optimize_action_sequence.assert_called_once()
        self.algo.mpc.reset_robot.assert_called_once()

    def test_middle_frame_failure_retries_and_restores_weights(self):
        self.algo.fix_orientation = True
        self.algo.servo = Mock()
        self.algo._goal_ok = True
        self.algo.cost_log_every = 0
        q = np.zeros(1, np.float32)
        self.algo.current_js = self.algo._make_js(q, q, q)
        self.algo._future_commands = Mock(return_value=(np.zeros((4, 1)), self.algo.current_js))
        self.algo._horizon_tcp_errors = Mock(side_effect=[
            (np.array([0, 0.00051, 0, 0]), np.zeros(4)),
            (np.zeros(4), np.array([0, 0, 2.1, 0])),
        ])
        weight = torch.tensor([1000.0])
        self.algo._w_live = {"scene_collision": [weight]}
        self.algo._w_base = {"scene_collision": [weight.clone()]}
        seen = []
        self.algo.mpc.optimize_action_sequence.side_effect = lambda _: seen.append(weight.item())
        batch, _ = self.algo.plan_batch(q)
        self.assertIsNone(batch)
        self.assertEqual(seen, [1000, 50])
        self.assertEqual(weight.item(), 1000)
        self.algo.mpc.reset_robot.assert_called_once()


class CudaGraphFallbackTest(unittest.TestCase):
    def test_capture_error_messages(self):
        for msg in (
            "CUDA error: operation failed due to a previous error during capture",
            "capture_end() must have been called before calling instantiate",
            "cuda graph capture failed",
        ):
            self.assertTrue(
                MpcNullspaceAlgorithm._is_cuda_graph_capture_error(RuntimeError(msg))
            )
        self.assertFalse(
            MpcNullspaceAlgorithm._is_cuda_graph_capture_error(RuntimeError("cuda oom"))
        )

    def test_ensure_loaded_rebuilds_without_cuda_graph(self):
        algo = MpcNullspaceAlgorithm("cpu", "", None)
        calls = []

        def load(_q):
            calls.append(bool(algo.use_cuda_graph))
            algo.mpc = object()
            algo.servo = object()
            if algo.use_cuda_graph:
                raise RuntimeError(
                    "CUDA error: operation failed due to a previous error during capture"
                )

        algo._load_mpc = load
        algo._recover_cuda = lambda: None
        algo.ensure_loaded(np.zeros(1, np.float32))
        self.assertEqual(calls, [True, False])
        self.assertFalse(algo.use_cuda_graph)
        self.assertIsNotNone(algo.mpc)

    def test_ensure_loaded_keeps_non_capture_errors(self):
        algo = MpcNullspaceAlgorithm("cpu", "", None)

        def load(_q):
            algo.mpc = object()
            raise RuntimeError("cuda oom")

        algo._load_mpc = load
        with self.assertRaisesRegex(RuntimeError, "cuda oom"):
            algo.ensure_loaded(np.zeros(1, np.float32))
        self.assertIsNone(algo.mpc)
        self.assertTrue(algo.use_cuda_graph)
