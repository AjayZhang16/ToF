"""W2 pure-Python control stack for MuJoCo.

Ported in spirit from the ROS2 `arms_ros2_control` stack, keeping the same
layering but dropping every ROS/ros2_control dependency:

    L4  tasks / pose targets   -> fsm.PoseState (Cartesian planning)  [OCS2 slot]
    L3  trajectory / FSM       -> fsm / trajectory / interpolation
    L2  command <-> state      -> robot.RobotModel
    L1  joint servo            -> MJCF `position` actuators
    L0  physics                -> mujoco.mj_step

What was kept from the original design:
  * FSM with HOLD / HOME / MOVEJ / POSE command codes (1/2/4/3)
  * TANH / LINEAR joint interpolation with configurable duration
  * joint-position clamping against the model limits
  * "send a Pose, get an internally interpolated Cartesian trajectory"
    (the `PoseBasedReferenceManager` semantic), now closed with damped
    least-squares IK instead of an MPC solve
  * joint mask so only selected joints are driven

What was dropped (documented in README):
  * OCS2 / DDP / MPC dynamics optimisation
  * self-collision constraints, velocity limits, body-relative terms
  * ROS topics, services, lifecycle, pluginlib, TF
"""
from .params import ControlParams, CONTROL_JOINTS, LEFT_ARM, RIGHT_ARM, HOME_POS, REST_POS
from .robot import RobotModel, JointSpec
from .interpolation import phase, InterpolationType
from .trajectory import JointTrajectory
from .kinematics import Kinematics
from .fsm import ArmFSM, FSMStateName, FSM_COMMANDS
from .controller import ArmController

__all__ = [
    "ControlParams",
    "CONTROL_JOINTS",
    "LEFT_ARM",
    "RIGHT_ARM",
    "HOME_POS",
    "REST_POS",
    "RobotModel",
    "JointSpec",
    "phase",
    "InterpolationType",
    "JointTrajectory",
    "Kinematics",
    "ArmFSM",
    "FSMStateName",
    "FSM_COMMANDS",
    "ArmController",
]
