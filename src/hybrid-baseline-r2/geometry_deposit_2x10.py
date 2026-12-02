"""Place a loaded group with Cartesian control, using only proprioception and a target pose."""

import mujoco
import numpy as np

from geometry_grasp_policy import TOOL_QUATERNION

MAX_PHASE_STEPS = {"transit": 64, "descend": 72, "release": 24, "retract": 55, "settle": 12}
HOLD_CENTER_ABOVE_WRIST_M = 0.0045


class FirstDepositServo:
    def __init__(self, env, target_xy_yaw, count, observation):
        if not 1 <= count <= 9:
            raise ValueError("First-deposit control expects a nonzero proper subset of a column")
        self.env = env
        x, y, yaw = np.asarray(target_xy_yaw, dtype=np.float64)
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError("Target pose must be finite")
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((cos_yaw, -sin_yaw, 0), (sin_yaw, cos_yaw, 0), (0, 0, 1)))
        canonical = np.empty(9)
        mujoco.mju_quat2Mat(canonical, TOOL_QUATERNION)
        tool_rotation = rotation @ canonical.reshape(3, 3)
        self.quaternion = np.empty(4)
        mujoco.mju_mat2Quat(self.quaternion, tool_rotation.ravel())

        scene = env.config.cookie_transfer
        origin = np.array([x, y, scene.target_bin_world_position_m[2]])
        slots = np.asarray(scene.target_slots_local_m)
        local_z = scene.target_floor_z_m + scene.bin_wall_thickness_m / 2 + scene.cookie_half_size_m[2]
        columns = np.unique(slots[:, 0])
        rows_by_column = [slots[np.isclose(slots[:, 0], column), 1] for column in columns]
        # The native front-view order was stable across all audited reset profiles.
        column = 1
        cell = np.array([
            columns[column] + (0.005 if column == 0 else 0.003),
            rows_by_column[column][:count].mean() - 0.004,
            local_z + 0.002,
        ])
        self.place = origin + rotation @ cell - np.array([0, 0, HOLD_CENTER_ABOVE_WRIST_M])
        self.above = self.place + np.array([0, 0, 0.060])
        self.retreat = self.place - tool_rotation[:, 1] * 0.085
        self.opening = float(env.last_applied_action[7])
        self.release_opening = min(1.0, float(observation["observation.state"][7]) + 0.080)
        self.phase = "transit"
        self.phase_step = 0
        self.step = 0
        self.lost_contact = 0
        self.failure = None
        self.transitions = [{"step": 0, "phase": self.phase}]
        self.target_column = column
        self.trace = []

    @property
    def finished(self):
        return self.phase == "done" or self.failure is not None

    def advance(self, phase):
        self.phase = phase
        self.phase_step = 0
        self.transitions.append({"step": self.step, "phase": phase})

    def move(self, observation, target, speed):
        state = observation["observation.eef_pose"]
        current, quaternion = np.asarray(state[:3]), np.asarray(state[3:7], dtype=np.float64)
        delta = target - current
        distance = np.linalg.norm(delta)
        desired = current + delta * min(1.0, speed / max(distance, 1e-9))
        angular_delta = np.empty(3)
        mujoco.mju_subQuat(angular_delta, self.quaternion, quaternion)
        angular_distance = np.linalg.norm(angular_delta)
        limited = angular_delta * min(1.0, 0.047 / max(angular_distance, 1e-9))
        desired_orientation = quaternion.copy()
        mujoco.mju_quatIntegrate(desired_orientation, limited, 1.0)
        action = self.env.last_applied_action.copy()
        action[:7] = self.env.solve_ik(desired, desired_orientation, initial_q=action[:7])
        action[7] = self.opening
        reached = distance < 0.0025 and angular_distance < 0.045
        return action, reached

    def act(self, observation):
        self.step += 1
        self.phase_step += 1
        pads = observation["observation.force"][12:14]
        self.trace.append({
            "step": self.step, "phase": self.phase, "force_n": pads.tolist(),
            "pose": observation["observation.eef_pose"][:7].tolist(),
            "measured_opening": float(observation["observation.state"][7]), "command_opening": self.opening,
        })
        if self.phase in ("transit", "descend"):
            self.lost_contact = self.lost_contact + 1 if min(pads) < 0.20 else 0
            if self.lost_contact >= 4:
                self.failure = "sustained loss of pad contact before release"
        if max(pads) > 14.0 or self.phase_step > MAX_PHASE_STEPS[self.phase]:
            self.failure = f"{self.phase} force or duration limit"
        if self.failure or self.phase == "settle":
            if self.phase == "settle" and self.phase_step >= MAX_PHASE_STEPS["settle"]:
                self.advance("done")
            return self.env.last_applied_action.copy()
        if self.phase == "transit":
            action, reached = self.move(observation, self.above, 0.005)
            if reached:
                self.advance("descend")
            return action
        if self.phase == "descend":
            distance = np.linalg.norm(self.place - observation["observation.eef_pose"][:3])
            action, reached = self.move(observation, self.place, 0.003 if distance > 0.015 else 0.0012)
            if reached:
                self.advance("release")
            return action
        if self.phase == "release":
            self.opening = min(self.release_opening, self.opening + 0.015)
            action, _ = self.move(observation, self.place, 0.001)
            if self.opening >= self.release_opening and self.phase_step >= 8:
                self.advance("retract")
            return action
        action, reached = self.move(observation, self.retreat, 0.005)
        if reached:
            self.advance("settle")
        return action
