"""L3: finite state machine (HOLD / HOME / MOVEJ / POSE).

Ported from `ocs2_arm_controller`'s FSM. State codes are kept identical to the
ROS2 project's `/fsm_command` values so behaviour and message semantics match:

    0 = invalid   1 = HOME   2 = HOLD   3 = OCS2/pose   4 = MOVEJ
"""
from __future__ import annotations

from enum import IntEnum
from typing import Optional, Sequence

import numpy as np

from .interpolation import InterpolationType, parse_interpolation_type
from .params import (
    FSM_CMD_HOLD,
    FSM_CMD_HOME,
    FSM_CMD_MOVEJ,
    FSM_CMD_POSE,
    SL,
    ControlParams,
)
from .robot import RobotModel
from .trajectory import JointTrajectory


class FSMStateName(IntEnum):
    INVALID = 0
    HOME = 1
    HOLD = 2
    POSE = 3   # ROS2: OCS2
    MOVEJ = 4


FSM_COMMANDS = {
    0: "INVALID",
    1: "HOME",
    2: "HOLD",
    3: "POSE",
    4: "MOVEJ",
}


class ArmFSM:
    """State machine + command bookkeeping for one arm controller.

    This class owns the trajectory generator; the actual IK for the POSE state
    lives in `ArmController` (it needs the Cartesian target, which the FSM does
    not model).
    """

    def __init__(self, robot: RobotModel, params: ControlParams) -> None:
        self.robot = robot
        self.params = params
        self.state = FSMStateName.HOLD
        self.hold_positions = robot.positions().copy()
        self.last_sent = self.hold_positions.copy()
        self.traj = JointTrajectory(
            interpolation=parse_interpolation_type(params.movej_interpolation,
                                                   InterpolationType.TANH),
            tanh_scale=params.movej_tanh_scale,
        )
        self._pose_target: Optional[tuple[np.ndarray, np.ndarray, slice]] = None

    # ------------------------------------------------------------- commands
    def home(self, index: int = 0) -> None:
        """Move to `home_pos` with HOME interpolation/duration."""
        goal = np.asarray(self.params.home_pos, dtype=float)
        self._start_joint_motion(goal, self.params.home_duration,
                                 parse_interpolation_type(
                                     self.params.home_interpolation,
                                     InterpolationType.TANH))
        self.state = FSMStateName.HOME

    def movej(self, target: Sequence[float],
              duration: Optional[float] = None) -> None:
        goal = np.asarray(target, dtype=float)
        if goal.size != self.robot.n_joints:
            raise ValueError(
                f"movej target must have {self.robot.n_joints} values, got {goal.size}"
            )
        self._start_joint_motion(
            goal,
            self.params.movej_duration if duration is None else duration,
            parse_interpolation_type(self.params.movej_interpolation,
                                     InterpolationType.TANH),
        )
        self.state = FSMStateName.MOVEJ

    def movej_waypoints(self, waypoints: Sequence[Sequence[float]],
                        total_duration: Optional[float] = None) -> None:
        """Multi-node joint trajectory (mirrors `setTrajectory`)."""
        self.hold_positions = self.last_sent.copy()
        self.traj.start_multi(waypoints, total_duration=total_duration)
        self.state = FSMStateName.MOVEJ

    def hold(self) -> None:
        """Freeze at the last commanded position."""
        self.hold_positions = self.last_sent.copy()
        self.traj.reset()
        self.state = FSMStateName.HOLD

    def set_pose_target(self, joint_target: Sequence[float],
                        duration: Optional[float] = None) -> None:
        """Called by the POSE state after IK resolves a joint target."""
        self._start_joint_motion(
            np.asarray(joint_target, dtype=float),
            self.params.pose_duration if duration is None else duration,
            parse_interpolation_type(self.params.movej_interpolation,
                                     InterpolationType.TANH),
        )
        self.state = FSMStateName.POSE

    def command(self, code: int) -> str:
        """Handle an `/fsm_command`-style integer. Returns a status string."""
        if code == FSM_CMD_HOLD:
            self.hold()
            return "HOLD"
        if code == FSM_CMD_HOME:
            self.home()
            return "HOME"
        if code == FSM_CMD_MOVEJ:
            self.state = FSMStateName.MOVEJ
            return "MOVEJ (awaiting target)"
        if code == FSM_CMD_POSE:
            self.state = FSMStateName.POSE
            self.traj.reset()
            return "POSE (awaiting pose target)"
        return f"IGNORED({code})"

    # -------------------------------------------------------------- stepping
    def _start_joint_motion(self, goal: np.ndarray, duration: float,
                            kind: InterpolationType) -> None:
        self.hold_positions = self.last_sent.copy()
        self.traj.interpolation = kind
        self.traj.start(self.last_sent, goal, duration)

    def is_settled(self) -> bool:
        """True once the current trajectory has finished."""
        return self.traj.completed

    def update(self, dt: float) -> np.ndarray:
        """Produce this tick's joint command and advance internal state."""
        if self.state == FSMStateName.HOLD:
            cmd = self.hold_positions.copy()
        else:
            nxt = self.traj.next(dt)
            if nxt is None:
                cmd = self.hold_positions.copy()
            else:
                cmd = nxt
            if self.traj.completed and self.state == FSMStateName.MOVEJ:
                # Stay in MOVEJ so the caller can send another target; the
                # command simply parks at the goal.
                pass

        cmd = self.robot.clamp(cmd)
        self.last_sent = cmd.copy()
        return cmd
