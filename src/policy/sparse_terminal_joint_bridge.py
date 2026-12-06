"""Find a high joint-space route for a verified short load using public observations."""

from collections import deque
from itertools import product

import mujoco
import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from sparse_terminal_transport import SparseTerminalTransportPolicy, TerminalPacketTransport
from controllers.two5_source1.geometry.path_feasibility import PathFeasibility, PublicPathIK
from controllers.two5_source1.geometry.perception import VisionEstimator


CROSS_STEP_RAD = .020
PLACE_STEP_M = .0012
TRACK_GAIN = .12
POSITION_TOLERANCE_M = .0025
ROTATION_TOLERANCE_RAD = .07


class LoadedJointPlanner:
    def __init__(self, config):
        vision = VisionEstimator(config)
        self.ik = PublicPathIK(vision.robot_model, config)
        self.envelopes = PathFeasibility(config)
        self.qids = np.asarray(self.ik.qids[:7])
        self.scene = config.cookie_transfer

    def fk(self, joints):
        work = self.ik.adapter._work
        work.qpos[self.qids] = joints
        mujoco.mj_kinematics(self.ik.model, work)
        return (
            work.site_xpos[self.ik.site].copy(),
            work.site_xmat[self.ik.site].reshape(3, 3).copy(),
        )

    @staticmethod
    def quaternion(rotation):
        result = np.empty(4)
        mujoco.mju_mat2Quat(result, np.asarray(rotation).reshape(-1))
        return result

    @staticmethod
    def orientation_delta(goal, current):
        result = np.empty(3)
        mujoco.mju_subQuat(result, goal, current)
        return result

    def solve(self, position, quaternion, seed):
        joints = self.ik.adapter.solve(position, quaternion, seed)
        actual, rotation = self.fk(joints)
        angle = self.orientation_delta(quaternion, self.quaternion(rotation))
        if (np.linalg.norm(actual - position) > POSITION_TOLERANCE_M
                or np.linalg.norm(angle) > ROTATION_TOLERANCE_RAD):
            return None
        return joints

    def descent(self, seed, hover, goal, quaternion):
        steps = max(2, int(np.ceil(np.linalg.norm(hover - goal) / PLACE_STEP_M)))
        path = []
        last = seed
        for position in np.linspace(hover, goal, steps + 1)[1:]:
            candidate = self.solve(position, quaternion, last)
            if candidate is None or max(abs(candidate - last)) > .08:
                return None
            path.append(candidate)
            last = candidate
        return path

    def clear_crossings(self, obs, goal, rotation, envelope, seeds, target):
        self.ik.public_kinematics(obs)
        state = np.asarray(obs["observation.state"], dtype=float)
        opening = state[7]
        initial = state[:7].copy()
        bounds = np.asarray(envelope, dtype=float)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
            return
        pieces = self.envelopes.gripper_vertices_tool(obs, opening)
        payload = np.asarray(list(product(*bounds)))
        vertices = np.vstack([payload, *pieces.values()])
        target_floor = float(target["center"][2])
        upper_rim = max(
            self.scene.source_floor_z_m + self.scene.source_bin_wall_height_m,
            target_floor + self.scene.target_bin_wall_height_m,
        )
        quaternion = self.quaternion(rotation)
        for height in (.860, .890):
            hover = np.r_[goal[:2], height]
            for seed in (*seeds, initial):
                destination = self.solve(hover, quaternion, seed)
                if destination is None:
                    continue
                steps = max(2, int(np.ceil(max(abs(destination - initial)) / CROSS_STEP_RAD)))
                crossing = np.linspace(initial, destination, steps + 1)[1:]
                low = np.inf
                for joints in np.vstack([initial, crossing]):
                    position, orientation = self.fk(joints)
                    low = min(low, float((vertices @ orientation.T + position)[:, 2].min()))
                    if low < upper_rim + .008:
                        break
                if low >= upper_rim + .008:
                    yield crossing, low - upper_rim, hover

    def plan(self, obs, goal, rotation, envelope, seeds, target):
        quaternion = self.quaternion(rotation)
        for crossing, margin, hover in self.clear_crossings(obs, goal, rotation, envelope, seeds, target):
            descent = self.descent(crossing[-1], hover, goal, quaternion)
            if descent is not None:
                return crossing, descent, margin, hover
        return None


class TerminalJointTransport(TerminalPacketTransport):
    def __init__(self, control, packet, emit):
        super().__init__(control, packet, emit)
        self.seeds = []
        self.grasp = None
        self.planner = None
        self.waypoints = None
        self.down = None
        self.previous = None
        self.goal = None
        self.guard_key = None
        self.arrival_age = 0
        self.anchor_wait = 0

    def record_seed(self, observation):
        if self.control.batch_index == 0 and self.control.stage in ("SELECT", "APPROACH", "ALIGN_APPROACH"):
            joints = np.asarray(observation["observation.state"][:7], dtype=float)
            if not self.seeds or np.linalg.norm(joints - self.seeds[-1]) >= .25:
                if len(self.seeds) < 6:
                    self.seeds.append(joints.copy())

    def prepare(self, obs, key):
        control = self.control
        scene = control._scene
        target = scene.get("target_box") or {}
        if not target.get("anchor_confirmed"):
            target = control._target_box_reference or {}
        if not target.get("anchor_confirmed") or target.get("center") is None:
            return False
        grasp = self.grasp or {}
        held_rotation = np.asarray(grasp.get("rotation_tool"), dtype=float)
        center_tool = np.asarray(grasp.get("center_tool"), dtype=float)
        if held_rotation.shape != (3, 3) or center_tool.shape != (3,):
            return False
        if not np.isfinite(held_rotation).all() or not np.isfinite(center_tool).all():
            return False
        yaw = float(target["yaw"])
        box_rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                                 [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        rotation = box_rotation @ held_rotation.T
        native_goal, native_rotation = control._place_pose(scene, 0.)
        center = np.asarray(native_goal) + np.asarray(native_rotation) @ np.asarray(
            control._held_center_local if control._held_center_local is not None else control._group_offset,
        )
        goal = center - rotation @ center_tool
        self.planner = LoadedJointPlanner(control.config)
        plan = self.planner.plan(obs, goal, rotation, grasp.get("bounds_tool"), self.seeds, target)
        if plan is None:
            self.emit({"event": "reject_public_terminal_joint_bridge", "batch": key[0],
                       "attempt": key[1], "reason": "No clear crossing and continuous descent"})
            self.interrupted.add(key)
            return False
        crossing, self.down, margin, hover = plan
        self.goal = (goal, rotation)
        self.hover = hover
        self.target_anchor = np.asarray(target["center"], dtype=float).copy()
        self.waypoints = deque(crossing)
        self.previous = np.asarray(obs["observation.state"][:7], dtype=float).copy()
        self.guard_key = key
        self.arrival_age = 0
        self.emit({
            "event": "begin_public_terminal_joint_bridge", "batch": key[0], "attempt": key[1],
            "cross_steps": len(crossing), "planned_rim_margin_m": margin,
            "placement_goal_m": goal.tolist(),
        })
        return True

    def path_command(self, obs, destination):
        control = self.control
        previous_pos, previous_rotation = self.planner.fk(self.previous)
        next_pos, next_rotation = self.planner.fk(destination)
        previous_q = self.planner.quaternion(previous_rotation)
        next_q = self.planner.quaternion(next_rotation)
        measured = np.asarray(obs["observation.eef_pose"][:7], dtype=float)
        translation = next_pos - previous_pos + TRACK_GAIN * (previous_pos - measured[:3])
        correction = self.planner.orientation_delta(previous_q, measured[3:])
        rotation = self.planner.orientation_delta(next_q, previous_q) + TRACK_GAIN * correction
        action = control._hold()
        action[:3] = np.clip(translation / control.translation_scale, -1., 1.)
        action[3:6] = np.clip(rotation / control.rotation_scale, -1., 1.)
        self.previous = destination
        control._progress(float(np.linalg.norm(next_pos - measured[:3])))
        if self.waypoints:
            control._last_progress = control.total_steps
        return action

    def reached_endpoint(self, obs, endpoint):
        measured = np.asarray(obs["observation.eef_pose"][:7], dtype=float)
        goal_rotation = self.planner.quaternion(self.goal[1])
        angle = np.linalg.norm(self.planner.orientation_delta(goal_rotation, measured[3:]))
        return np.linalg.norm(endpoint - measured[:3]) <= POSITION_TOLERANCE_M and angle <= ROTATION_TOLERANCE_RAD

    def stop_bridge(self, reason):
        control = self.control
        self.interrupted.add(self.guard_key)
        self.guard_key = self.active = self.waypoints = None
        self.emit({"event": "abort_public_terminal_joint_bridge", "reason": reason})
        control._b2_begin(reason)
        return control._hold(), False

    def servo(self, obs, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        key = control.batch_index, report.get("attempt")
        if self.guard_key is not None and (
            key != self.guard_key or control.stage not in ("TRANSPORT", "PLACE")
        ):
            self.interrupted.add(self.guard_key)
            self.guard_key = self.active = self.waypoints = None
        if self.guard_key == key and control.stage in ("TRANSPORT", "PLACE"):
            pads = np.asarray(obs["observation.force"])[12:14]
            if (not np.isfinite(pads).all() or min(pads) < .20 or max(pads) > 5.
                    or not self.payload_verified(report)):
                return self.stop_bridge("Public grasp force or count changed during the planned motion")
            if control.stage == "PLACE" and self.down is not None:
                control._placement_goal = self.goal
                self.waypoints = deque(self.down)
                self.down = None
                self.arrival_age = 0
            if self.waypoints:
                return self.path_command(obs, self.waypoints.popleft()), False
            endpoint = self.hover if control.stage == "TRANSPORT" else self.goal[0]
            action = self.path_command(obs, self.previous)
            self.arrival_age += 1
            if self.arrival_age < 8 or not self.reached_endpoint(obs, endpoint):
                if self.arrival_age > 35:
                    return self.stop_bridge("Public position or orientation failed to settle")
                return action, False
            if control.stage == "TRANSPORT":
                observed = control._scene.get("target_box") or {}
                center = np.asarray(observed.get("center"), dtype=float)
                if (not observed.get("anchor_confirmed") or center.shape != (3,)
                        or not np.isfinite(center).all() or np.linalg.norm(center - self.target_anchor) > .006):
                    return self.stop_bridge("The current RGB rim no longer supports the placement target")
                control._v9_preplace_observed.add(control.batch_index)
                control._target_box_reference = dict(observed)
                control._place_box_frozen = True
                self.emit({"event": "reach_public_terminal_joint_hover", "batch": key[0]})
            else:
                self.guard_key = self.active = self.waypoints = None
                self.crossed.add(key)
                self.emit({"event": "reach_public_terminal_joint_placement", "batch": key[0]})
            return action, True

        if control.stage == "TRANSPORT" and self.active is None and self.payload_verified(report):
            held = control._scene.get("held") or {}
            if held.get("count") == 4 and float(held.get("pose_confidence") or 0.) >= .60:
                self.grasp = {name: held.get(name) for name in (
                    "center_tool", "rotation_tool", "bounds_tool",
                )}
        if control.stage == "TRANSPORT" and self.active is not None and self.guard_key is None:
            height = float(np.asarray(obs["observation.eef_pose"])[2])
            if height >= self.active["origin"][2] - .002 and key not in self.interrupted:
                if self.prepare(obs, key):
                    return self.path_command(obs, self.waypoints.popleft()), False
                self.anchor_wait += 1
                if key in self.interrupted or self.anchor_wait > 12:
                    self.guard_key = key
                    return self.stop_bridge("A protected crossing could not be planned")
                action, _ = self.original_servo(
                    obs, self.active["origin"], self.active["initial_rotation"], .0012,
                )
                return action, False
        return super().servo(obs, target, rotation, speed, tolerance)


class SparseTerminalJointPolicy(SparseTerminalTransportPolicy):
    def start(self, observation):
        super().start(observation)
        if self.terminal_transport is not None:
            self.remove_terminal_transport()
            control = policy_controller(self)
            self.terminal_transport = TerminalJointTransport(control, self.opening_packet, self.emit_neural)
            self.terminal_transport.record_seed(observation)

    def act(self, observation, task=""):
        if self.terminal_transport is not None:
            self.terminal_transport.record_seed(observation)
        return super().act(observation, task)


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTerminalJointPolicy)
