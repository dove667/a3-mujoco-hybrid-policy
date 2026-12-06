"""Track the checked arm configuration during an empty sparse-pair approach."""

from collections import deque

import mujoco
import numpy as np


def plan_pair_joint_approach(planner, control, observation, waypoint, source_box):
    ik = planner.ik
    original_solve = ik.adapter.solve
    samples = [np.asarray(observation["observation.state"][:7], dtype=float)]

    def record(position, quaternion, seed):
        solution = original_solve(position, quaternion, seed)
        samples.append(solution.copy())
        return solution

    ik.adapter.solve = record
    try:
        result = ik.check_ik_path(observation, [waypoint], position_tolerance_m=.0013,
                                  rotation_tolerance_rad=.04)
    finally:
        ik.adapter.solve = original_solve
    if result["state"] != "reachable" or result["max_sample_joint_delta_rad"] > .35:
        return None

    work, _ = ik.public_kinematics(observation)
    addresses = list(ik.qids[:7])
    opening = float(observation["observation.state"][7])
    joints, path = [], []
    for start, goal in zip(samples[:-1], samples[1:], strict=True):
        steps = max(1, int(np.ceil(np.max(np.abs(goal - start)) / .015)))
        for target in np.linspace(start, goal, steps + 1)[1:]:
            work.qpos[addresses] = target
            mujoco.mj_kinematics(ik.model, work)
            joints.append(target.copy())
            path.append(dict(position=work.site_xpos[ik.site].copy(),
                             rotation=work.site_xmat[ik.site].reshape(3, 3).copy(),
                             opening=opening, carrying=False, box_key="source_box"))

    half = np.asarray(control.half_size, dtype=float).copy()
    half += [.003, .008, .003]
    pair = {"object_id": "visible_source_pair", "frame": "world", "box_key": "source_box",
            "center_world": np.asarray(control._selected_center).copy(), "half_size": half}
    scene = {"source_box": source_box, "path_scope": "empty_hand_observation"}
    clearance = planner.checker.check_path(observation, path, None, scene, protected_objects=[pair])
    return joints if clearance["state"] == "feasible" else None


class SparsePairJointApproach:
    def __init__(self, control, transfer, observation, joints, emit):
        self.control = control
        self.transfer = transfer
        self.emit = emit
        self.pending = None
        self.joints = deque(joints)
        self.right = np.asarray(observation["observation.state"][8:], dtype=float).copy()
        self.min_approach_height = min(float(observation["observation.eef_pose"][2]),
                                       float(control._high[2])) - .006
        self.original_servo = control._servo
        self.original_act = transfer.act
        self.servo_wrapper = self.servo
        self.act_wrapper = self.act
        control._servo = self.servo_wrapper
        transfer.act = self.act_wrapper

    def restore(self):
        if self.transfer.act is self.act_wrapper:
            self.transfer.act = self.original_act
        if self.control._servo is self.servo_wrapper:
            self.control._servo = self.original_servo

    def act(self, observation, task=""):
        self.pending = None
        action = self.original_act(observation, task)
        if self.pending is None:
            return action
        row = self.transfer.trace[-1]
        row["cartesian_hold_before_sparse_joint_approach"] = row["action"]
        row["action"] = self.pending.tolist()
        return self.pending

    def servo(self, observation, position, rotation, speed=.004, tolerance=.0025):
        control = self.control
        if control.stage != "APPROACH":
            return self.original_servo(observation, position, rotation, speed, tolerance)
        wrist, measured_rotation = control._snapshot_pose(observation)
        if (wrist[2] < self.min_approach_height or max(control._touch(observation)) > .12
                or observation.get("safety_stop")):
            control._start_source_recovery("certified joint approach lost empty clearance")
            return control._hold(), False
        joints = np.asarray(observation["observation.state"][:7], dtype=float)
        next_joints = self.joints[0]
        reached = np.max(np.abs(next_joints - joints)) <= .009
        if reached and len(self.joints) > 1:
            self.joints.popleft()
            next_joints = self.joints[0]
            reached = False
            control._waypoint_reached()
        self.pending = np.r_[next_joints, np.clip(control.opening, 0., 1.), self.right]
        if (reached and np.linalg.norm(wrist - position) <= tolerance
                and np.trace(measured_rotation.T @ rotation) >= 1 + 2 * np.cos(.07)):
            self.emit({"event": "reach_outer_sparse_pair_joint_approach", "batch": control.batch_index})
            return control._hold(), True
        return control._hold(), False
