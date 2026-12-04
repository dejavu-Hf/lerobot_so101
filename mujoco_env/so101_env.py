"""SO-101 keyboard practice adapter for the shared MuJoCo preview.

Cartesian control uses XYZ, tool pitch, and wrist roll (five arm tasks),
not an unconstrained six-dimensional end-effector pose.
"""

import time

import glfw
import mujoco
import numpy as np

from .mujoco_parser import MuJoCoParserClass
from .transforms import r2rpy


class SO101Env:
    ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    GRIPPER_OPEN = 1.0
    GRIPPER_CLOSED = 0.0
    POSITION_STEP = 0.0025
    ANGLE_STEP = 0.025

    def __init__(self, xml_path, seed=0, show_viewer=True, *, flexible_pitch=False, model=None):
        self.env = MuJoCoParserClass(name="SO101", rel_xml_path=str(xml_path), verbose=False, model=model)
        self.joint_names = list(self.ARM_JOINTS) + ["gripper"]
        model = self.env.model
        self.qpos_indices = np.array(self.env.get_idxs_fwd(self.joint_names))
        self.dof_indices = np.array(self.env.get_idxs_jac(self.ARM_JOINTS))
        self.actuator_indices = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.joint_names
        ])
        if np.any(self.actuator_indices < 0):
            raise ValueError("SO101 actuator mapping is incomplete")
        self.limits = np.array([
            model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in self.joint_names
        ])
        self.limits[:, 0] = np.maximum(self.limits[:, 0], model.actuator_ctrlrange[self.actuator_indices, 0])
        self.limits[:, 1] = np.minimum(self.limits[:, 1], model.actuator_ctrlrange[self.actuator_indices, 1])
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        if self.site_id < 0:
            raise ValueError("SO101 TCP site gripperframe is missing")
        self.ik_data = mujoco.MjData(model)
        self.jacobian = np.zeros((3, model.nv))
        self.control_mode = "tcp"
        self.flexible_pitch = flexible_pitch
        self._limit_until = 0.0
        self.reset(seed=seed)
        if show_viewer:
            self.env.init_viewer(distance=0.95, elevation=-25, azimuth=135,
                                 lookat=[0.20, 0, 0.16], use_rgb_overlay=False)

    def _forward_ik(self, arm):
        self.ik_data.qpos[:] = self.env.data.qpos
        self.ik_data.qpos[self.qpos_indices[:5]] = arm
        mujoco.mj_kinematics(self.env.model, self.ik_data)
        mujoco.mj_comPos(self.env.model, self.ik_data)
        return self.ik_data.site_xpos[self.site_id].copy()

    def solve_ik(self, position, pitch, roll):
        """Solve XYZ + planar tool pitch + roll without changing live physics."""
        arm = self.q[:5].copy()
        best = arm.copy()
        best_score = float("inf")
        orientation_weight = 0.05
        for _ in range(50):
            current = self._forward_ik(arm)
            error = np.concatenate((
                position - current,
                [orientation_weight * (pitch - arm[1:4].sum()),
                 orientation_weight * (roll - arm[4])],
            ))
            score = float(error @ error)
            if score < best_score:
                best, best_score = arm.copy(), score
            if np.linalg.norm(error[:3]) < 0.0005 and np.linalg.norm(error[3:]) < 0.001:
                break
            mujoco.mj_jacSite(self.env.model, self.ik_data, self.jacobian, None, self.site_id)
            jacobian = np.vstack((
                self.jacobian[:, self.dof_indices],
                orientation_weight * np.array([0., 1., 1., 1., 0.]),
                orientation_weight * np.array([0., 0., 0., 0., 1.]),
            ))
            delta = np.linalg.solve(jacobian.T @ jacobian + 0.003**2 * np.eye(5),
                                    jacobian.T @ error)
            largest = np.max(np.abs(delta))
            if largest > 0.10:
                delta *= 0.10 / largest
            arm = np.clip(arm + delta, self.limits[:5, 0] + 0.001,
                          self.limits[:5, 1] - 0.001)
        reached = self._forward_ik(best)
        position_error = float(np.linalg.norm(position - reached))
        orientation_error = max(abs(pitch - best[1:4].sum()), abs(roll - best[4]))
        return best, position_error, orientation_error

    def _sync_target(self):
        self.target_position = self._forward_ik(self.q[:5])
        self.target_pitch = float(self.q[1:4].sum())
        self.target_roll = float(self.q[4])

    def _solve_translation(self, position, roll):
        for adjustment in (0.0, 0.12, -0.12, 0.24, -0.24, 0.40, -0.40, 0.65, -0.65):
            pitch = self.target_pitch + adjustment
            arm, position_error, orientation_error = self.solve_ik(position, pitch, roll)
            if position_error < 0.0015 and orientation_error < 0.04:
                return arm
        return None

    def reset(self, seed=0):
        self.env.reset(step=False)
        self.q = np.array([0., -0.70, 0.80, 0.40, 0., self.GRIPPER_OPEN])
        self.q = np.clip(self.q, self.limits[:, 0], self.limits[:, 1])
        self.env.data.qpos[self.qpos_indices] = self.q
        self.env.data.ctrl[self.actuator_indices] = self.q
        mujoco.mj_forward(self.env.model, self.env.data)
        self.gripper_state = False
        self._limit_until = 0.0
        for _ in range(100):
            self.step_env()
        self._sync_target()

    def step_env(self):
        controls = np.zeros(self.env.model.nu)
        controls[self.actuator_indices] = self.q
        self.env.step(controls)

    def teleop_robot(self, *, pressed=None, held=None):
        pressed = pressed if pressed is not None else self.env.is_key_pressed_once
        held = held if held is not None else self.env.is_key_pressed_repeat
        if pressed(key=glfw.KEY_Z):
            return np.zeros(7, dtype=np.float32), True
        if pressed(key=glfw.KEY_J):
            self.control_mode = "joints" if self.control_mode == "tcp" else "tcp"
            self._sync_target()
            print("SO101 control mode:", self.control_mode)
        if pressed(key=glfw.KEY_SPACE):
            self.gripper_state = not self.gripper_state
        action = np.zeros(7, dtype=np.float32)
        if self.control_mode == "tcp":
            for key, axis, sign in ((glfw.KEY_W, 0, -1), (glfw.KEY_S, 0, 1),
                                    (glfw.KEY_A, 1, -1), (glfw.KEY_D, 1, 1),
                                    (glfw.KEY_R, 2, 1), (glfw.KEY_F, 2, -1)):
                if held(key=key):
                    action[axis] += sign * self.POSITION_STEP
            for key, index, sign in ((glfw.KEY_UP, 3, -1), (glfw.KEY_DOWN, 3, 1),
                                     (glfw.KEY_Q, 4, 1), (glfw.KEY_E, 4, -1),
                                     (glfw.KEY_LEFT, 5, 1), (glfw.KEY_RIGHT, 5, -1)):
                if held(key=key):
                    action[index] += sign * self.ANGLE_STEP
        else:
            for key, joint, sign in ((glfw.KEY_A, 0, 1), (glfw.KEY_D, 0, -1),
                                     (glfw.KEY_LEFT, 0, 1), (glfw.KEY_RIGHT, 0, -1),
                                     (glfw.KEY_W, 1, 1), (glfw.KEY_S, 1, -1),
                                     (glfw.KEY_R, 2, 1), (glfw.KEY_F, 2, -1),
                                     (glfw.KEY_UP, 3, 1), (glfw.KEY_DOWN, 3, -1),
                                     (glfw.KEY_Q, 4, 1), (glfw.KEY_E, 4, -1)):
                if held(key=key):
                    action[joint] += sign * self.ANGLE_STEP
        action[6] = self.GRIPPER_CLOSED if self.gripper_state else self.GRIPPER_OPEN
        return action, False

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("SO101 preview actions must have seven finite values")
        self.q[5] = np.clip(action[6], *self.limits[5])
        if self.control_mode == "joints":
            self.q[:5] = np.clip(self.q[:5] + action[:5], self.limits[:5, 0], self.limits[:5, 1])
            self._sync_target()
        elif np.any(action[:6]):
            position = self.target_position + action[:3]
            if action[5]:
                # 底座转动同时改变末端方位，不要求五轴机械臂实现任意六维姿态。
                # Base rotation changes position heading, respecting the five-axis arm.
                angle = action[5]
                rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle), np.cos(angle)]])
                pivot = np.array([0.0388353, 0.])
                position[:2] = pivot + rotation @ (position[:2] - pivot)
            position = np.clip(position, [-0.30, -0.40, 0.025], [0.45, 0.40, 0.45])
            pitch = self.target_pitch + action[3]
            roll = np.clip(self.target_roll + action[4], *self.limits[4])
            if self.flexible_pitch and not np.any(action[3:6]):
                # Translation may bend the wrist to stay inside the joint ranges.
                arm = self._solve_translation(position, roll)
                if arm is not None:
                    pitch = float(arm[1:4].sum())
            else:
                arm, position_error, orientation_error = self.solve_ik(position, pitch, roll)
                if position_error >= 0.004 or orientation_error >= 0.08:
                    arm = None
            if arm is not None:
                self.q[:5] = arm
                self.target_position, self.target_pitch, self.target_roll = position, pitch, roll
                self._limit_until = 0.0
            else:
                self._limit_until = time.perf_counter() + 0.5
        return self.get_joint_state()

    def get_joint_state(self):
        return self.env.data.qpos[self.qpos_indices].astype(np.float32).copy()

    def get_ee_pose(self):
        position, rotation = self.env.get_pR_site("gripperframe")
        return np.concatenate((position, r2rpy(rotation))).astype(np.float32)

    def get_preview_status(self):
        mode = "TCP | J: JOINTS" if self.control_mode == "tcp" else "JOINTS | J: TCP"
        limit = " | IK LIMIT" if time.perf_counter() < self._limit_until else ""
        return f"SO101 {mode}{limit}"
