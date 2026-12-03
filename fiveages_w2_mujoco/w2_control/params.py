"""Static configuration for the W2 arm control stack.

Values are copied from the ROS2 project so behaviour matches:
  * joint names / order   <- fa-w2-description/config/ros2_control/ros2_controllers.yaml
  * home / rest poses     <- ocs2_wbc_controller `home_pos` / `rest_pos`
  * interpolation params  <- ocs2_arm_controller `home_duration` / `movel_duration`

Note on home_pos layout: the YAML comment claims
[waist(4) | head(2) | left(7) | right(7)] but the actual numbers are laid out as
[waist(4) | left(7) | right(7) | head(2)]. We follow the numbers and re-order
here into the canonical CONTROL_JOINTS order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Canonical joint order. This deliberately matches the MJCF actuator order
# (actuator id 0..19) so `ctrl[i]` maps 1:1 to `CONTROL_JOINTS[i]`.
BODY_JOINTS = ["body_joint1", "body_joint2", "body_joint3", "body_joint4"]
HEAD_JOINTS = ["head_joint1", "head_joint2"]
LEFT_ARM = ["left_joint1", "left_joint2", "left_joint3", "left_joint4",
            "left_joint5", "left_joint6", "left_joint7"]
RIGHT_ARM = ["right_joint1", "right_joint2", "right_joint3", "right_joint4",
             "right_joint5", "right_joint6", "right_joint7"]

CONTROL_JOINTS = BODY_JOINTS + HEAD_JOINTS + LEFT_ARM + RIGHT_ARM

# Slices into CONTROL_JOINTS
SL = {
    "body": slice(0, 4),
    "head": slice(4, 6),
    "left": slice(6, 13),
    "right": slice(13, 20),
}

HOME_POS = [
    # body (waist)
    -0.899, -1.714, -0.865, 0.0,
    # head  (YAML tail: 0.0, 0.0)
    0.0, 0.0,
    # left arm
    1.457133809892805, -1.0633699963902674, -1.1994065285584414,
    -0.8074199090303408, -0.6949558811978124, -0.6864381599253574,
    -0.1295225067208675,
    # right arm
    -1.457133809892805, -1.0633699963902674, 1.1994065285584414,
    -0.8074199090303408, 0.6949558811978124, -0.6864381599253574,
    0.1295225067208675,
]

REST_POS = [
    -1.353, -2.660, -1.307, 0.0,
    0.0, 0.0,
    2.502, -1.528, -1.562, -1.680, 0.0, -0.787, 0.0,
    -2.502, -1.528, 1.562, -1.680, 0.0, -0.787, 0.0,
]

# Hand joint defaults: fully open (all zeros are within the 0..limit ranges).
HAND_OPEN = {"left": 0.0, "right": 0.0}


@dataclass
class ControlParams:
    """Tunables mirroring the ROS2 controller parameters."""

    # --- timing (ocs2_arm_controller) ---
    home_duration: float = 5.0          # home_duration
    movej_duration: float = 3.0         # movej_duration
    movel_duration: float = 2.0         # movel_duration
    pose_duration: float = 2.0          # PoseBasedReferenceManager moveL_duration

    # --- interpolation ---
    home_interpolation: str = "tanh"    # home_interpolation_type
    movej_interpolation: str = "tanh"   # movej_interpolation_type
    movej_tanh_scale: float = 3.0       # movej_tanh_scale

    # --- servo ---
    # MJCF position actuators already provide the PD loop. Gravity/Coriolis
    # feed-forward is added through `qfrc_applied` (see
    # RobotModel.apply_gravity_compensation) because a pure position servo
    # leaves a steady-state droop of tau_bias / kp - measured at ~0.12 rad on
    # the waist joints and ~45 mm at the end effector. The ROS2 stack solves
    # this with arms_controller_common::GravityCompensation; this is the
    # equivalent feed-forward term.
    gravity_compensation: bool = True

    # --- FSM / safety ---
    hold_position_threshold: float = 0.1   # hold_position_threshold
    collision_check: bool = True           # mirrors self-collision guard

    # --- IK (replaces OCS2 MPC for the POSE state) ---
    ik_max_iters: int = 200
    ik_tol: float = 5e-4                # position error tolerance (m)
    ik_rot_tol: float = 5e-3            # orientation error tolerance (rad)
    ik_damping: float = 0.05
    ik_step_limit: float = 0.2          # max |dq| per iteration (rad)
    ik_nullspace_posture: float = 0.01  # pull toward rest pose
    # Accept a partially converged solution instead of dropping it. Without
    # this a transient near-singular zone stalls the arm while the target keeps
    # moving, which showed up as 90 mm spikes while tracing a circle.
    # 50 mm is deliberately loose: the residual becomes a slightly clipped
    # target rather than a stalled arm, and the servo ramp smooths it out.
    ik_accept_partial: bool = True
    ik_accept_tol: float = 0.05

    # --- default targets ---
    left_ee_body: str = "left_tcp"
    right_ee_body: str = "right_tcp"

    home_pos: list = field(default_factory=lambda: list(HOME_POS))
    rest_pos: list = field(default_factory=lambda: list(REST_POS))


# FSM command codes, identical to the ROS2 project's /fsm_command values.
FSM_CMD_HOME = 1
FSM_CMD_HOLD = 2
FSM_CMD_POSE = 3     # ROS2: OCS2 state
FSM_CMD_MOVEJ = 4
