"""Servo to a visual pinch goal and hand back to the learned policy at contact."""

import numpy as np

TOOL_QUATERNION = np.asarray([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
INSERT_OPENING = 0.45
MIN_OPENING = 0.277
CLEARANCE_M = 0.082
MAX_PHASE_STEPS = {"approach": 60, "preclose": 35, "descend": 75, "close": 45,
                   "reopen": 25, "realign": 20}


class GeometryGraspPolicy:
    def __init__(self, actor, variant="nominal"):
        self.actor = actor
        self.variant = variant
        self.env = None
        self.set_load(5)

    def set_load(self, count):
        if type(count) is not int or not 1 <= count <= 10:
            raise ValueError("Supported source loads contain one through ten cookies")
        if count == 5:
            self.insert_opening = INSERT_OPENING
            self.minimum_opening = MIN_OPENING
            self.secure_opening = 0.315
            return
        contact_opening = 0.07446 * count - 0.06311
        self.minimum_opening = max(0.0, contact_opening - 0.032)
        self.secure_opening = contact_opening + 0.006
        self.insert_opening = contact_opening + 0.141

    def bind_env(self, env):
        self.env = env

    def reset(self, context):
        self.actor.reset(context)
        self.events = []
        self.reset_grasp()

    def reset_grasp(self):
        self.phase = "inactive"
        self.step = 0
        self.phase_step = 0
        self.stable = 0
        self.goal = None
        self.jaw_command = 1.0
        self.commanded_xyz = None
        self.refined_goal = None
        self.refinement_attempted = False

    def advance(self, phase, reason=None):
        self.phase = phase
        self.phase_step = 0
        self.events.append({"step_after_fork": self.step, "phase": phase, "reason": reason})

    def set_goal(self, xyz):
        if xyz is None:
            self.advance("learned", "no_contiguous_visual_group")
            return
        goal = np.asarray(xyz, dtype=np.float64)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("Expected a finite Cartesian wrist goal")
        if not (0.055 <= goal[0] <= 0.140 and 0.20 <= goal[1] <= 0.37 and 0.755 <= goal[2] <= 0.790):
            self.advance("learned", "visual_goal_outside_calibrated_source")
            return
        self.goal = goal
        self.advance("approach")

    def cartesian_action(self, position, observation, max_translation):
        pose = observation["observation.eef_pose"]
        current = pose[:3]
        distance = np.linalg.norm(position - current)
        anchor = current if self.commanded_xyz is None or self.variant in ("nominal", "slow-refine") else self.commanded_xyz
        offset = position - anchor
        desired = anchor + offset * min(1.0, max_translation / max(np.linalg.norm(offset), 1e-9))
        lead = desired - current
        desired = current + lead * min(1.0, 0.010 / max(np.linalg.norm(lead), 1e-9))
        self.commanded_xyz = desired
        rotation = TOOL_QUATERNION
        actual = np.asarray(pose[3:7])
        if np.dot(rotation, actual) < 0:
            actual = -actual
        amount = min(1.0, 0.020 / max(np.linalg.norm(rotation - actual), 1e-9))
        orientation = actual + amount * (rotation - actual)
        orientation /= np.linalg.norm(orientation)
        action = self.env.last_applied_action.copy()
        action[:7] = self.env.solve_ik(desired, orientation, initial_q=action[:7])
        action[7] = self.jaw_command
        reached = distance <= 0.0025 and abs(np.dot(actual, rotation)) >= 0.9997
        return action, reached

    def begin_refinement(self, pads):
        fingers = self.env._left_finger_geoms
        pad_centers = self.env.data.geom_xpos[list(fingers)]
        direction = pad_centers[int(np.argmax(pads))] - pad_centers.mean(axis=0)
        along_source = 1.0 if direction[1] >= 0 or max(pads) < 0.025 else -1.0
        self.refined_goal = self.goal + np.asarray([0, along_source * 0.0035, 0])
        self.refinement_attempted = True
        self.advance("reopen", "bilateral_contact_not_detected")
        self.events[-1]["new_goal_xyz_m"] = self.refined_goal.tolist()

    def refine(self, observation):
        if self.phase == "reopen":
            self.jaw_command = min(self.insert_opening, self.jaw_command + 0.05)
            position = self.goal + np.asarray([0, 0, 0.008])
            action, arrived = self.cartesian_action(position, observation, 0.0025)
            if arrived and observation["observation.state"][7] >= self.insert_opening - 0.015:
                self.advance("realign")
            return action
        high = self.refined_goal + np.asarray([0, 0, 0.008])
        action, arrived = self.cartesian_action(high, observation, 0.0020)
        if arrived:
            self.goal = self.refined_goal
            self.advance("descend")
        return action

    def act(self, observation, task=""):
        self.step += 1
        if self.phase in ("inactive", "learned"):
            return self.actor.act(observation, task)
        self.phase_step += 1
        pads = observation["observation.force"][12:14]
        grip = observation["observation.state"][7]
        if self.phase_step > MAX_PHASE_STEPS[self.phase] or max(pads) > 18.0:
            self.advance("learned", f"{self.phase}_timeout_or_force_limit")
            return self.actor.act(observation, task)
        if self.phase in ("reopen", "realign"):
            return self.refine(observation)
        if self.phase in ("approach", "preclose"):
            high = self.goal + np.asarray([0, 0, CLEARANCE_M])
            if self.phase == "preclose":
                self.jaw_command = max(self.insert_opening, self.jaw_command - 0.08)
            action, reached = self.cartesian_action(high, observation, 0.0045)
            if self.phase == "approach" and reached:
                self.advance("preclose")
            elif self.phase == "preclose" and reached and grip <= self.insert_opening + 0.015:
                self.advance("descend")
            return action
        if self.phase == "descend":
            distance = np.linalg.norm(self.goal - observation["observation.eef_pose"][:3])
            action, reached = self.cartesian_action(self.goal, observation, 0.0035 if distance > 0.015 else 0.0010)
            if reached:
                self.advance("close")
            return action

        self.stable = self.stable + 1 if grip <= self.secure_opening and min(pads) >= 0.8 else 0
        if self.stable >= 3:
            self.advance("learned", "bilateral_contact_in_secure_jaw_range")
            return self.actor.act(observation, task)
        if (self.variant in ("refine", "slow-refine") and not self.refinement_attempted and self.phase_step >= 36
                and self.jaw_command <= self.minimum_opening and self.stable == 0):
            self.begin_refinement(pads)
            return self.refine(observation)
        self.jaw_command = max(self.minimum_opening, self.jaw_command - 0.006)
        action, _ = self.cartesian_action(self.goal, observation, 0.0008)
        return action
