"""Retry a wall-side placement once after premature contact."""

import numpy as np


class PlacementContactRecovery:
    MIN_CONFIRMING_PAD_N = 0.0
    FORCE_DROP_N = .9
    FINGER_CONTACT_N = 1.75
    MIN_LIFT_M = .008
    MAX_LIFT_M = .020
    MAX_RECOVERY_STEPS = 35
    FINAL_DESCENT_ZONE_M = .035
    FINAL_DESCENT_XY_TOLERANCE_M = .012
    FINAL_DESCENT_STEP_M = .0012

    def __init__(self, control, offset, emit, *, contact_confirmation_steps=0):
        self.control = control
        self.offset = offset
        self.emit = emit
        self.contact_confirmation_steps = contact_confirmation_steps
        self.original = control._servo
        self.wrapper = self.servo
        self.attempt = None
        self.previous = None
        self.force_drop_step = None
        self.recovery = None
        self.retried = set()
        self.slowed = set()
        control._servo = self.wrapper

    def restore(self):
        if self.control._servo is not self.wrapper:
            raise RuntimeError("Another component replaced the placement-contact hook")
        self.control._servo = self.original

    def abandon(self, why):
        self.recovery = None
        self.retried.add(self.attempt)
        control = self.control
        if callable(getattr(control, "_b2_begin", None)):
            control._b2_begin(why)
        else:
            control._start_source_recovery(why, carrying=True)
        return control._hold(), False

    def begin(self, observation, pads):
        control = self.control
        prior_hover = getattr(control, "_target_clear_pose", None)
        reference = control._target_box_reference or {}
        yaw = reference.get("yaw")
        if prior_hover is None or yaw is None or not np.isfinite(yaw):
            return self.abandon("Placement contact without a confirmed retreat height")
        position, rotation = control._snapshot_pose(observation)
        height = min(float(prior_hover[0][2]), float(position[2]) + self.MAX_LIFT_M)
        if height - position[2] < self.MIN_LIFT_M:
            return self.abandon("Placement contact without enough previously reached lift clearance")
        retreat = np.r_[position[:2], height]
        local_x = float(np.asarray(control._expected_local_center)[0])
        if not np.isfinite(local_x) or abs(local_x) < .015:
            return self.abandon("Placement contact without a clear wall-side lane")
        local_shift = -np.copysign(self.offset, local_x)
        correction = local_shift * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        self.retried.add(self.attempt)
        self.recovery = (retreat, rotation.copy(), correction, local_shift, control.total_steps, "raise")
        self.emit({"event": "recover_wall_side_descent_contact", "motor": control.total_steps,
                   "retry_world_offset_m": correction.tolist(), "pad_peak_n": float(max(pads))})
        return self.recover_step(observation, pads)

    def recover_step(self, observation, pads):
        control = self.control
        retreat, rotation, correction, local_shift, started, stage = self.recovery
        if (control.total_steps - started >= self.MAX_RECOVERY_STEPS
                or min(pads) < .1 or max(pads) > 8):
            return self.abandon("Placement retreat did not retain the packet and clearance")
        control._request_held_refresh = True
        waypoint = retreat if stage == "raise" else retreat + correction
        action, reached = self.original(observation, waypoint, rotation, .003, .00075)
        if reached and stage == "raise":
            self.recovery = (retreat, rotation, correction, local_shift, started, "shift")
        elif reached:
            position, angle = control._placement_goal
            corrected_goal = np.asarray(position) + correction
            control._placement_goal = (corrected_goal, angle)
            control._expected_local_center = np.asarray(control._expected_local_center) + [local_shift, 0., 0.]
            control.current_report["placement_goal_position"] = corrected_goal.tolist()
            self.recovery = self.previous = None
            self.emit({"event": "retry_wall_side_descent_after_contact", "motor": control.total_steps})
        return action, False

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        if (control.stage != "PLACE" or control._placement_goal is None
                or report.get("count_verified") is not True or report.get("attempt") is None):
            self.attempt = self.previous = self.recovery = None
            self.force_drop_step = None
            return self.original(observation, target, rotation, speed, tolerance)

        key = (control.batch_index, report["attempt"])
        if key != self.attempt:
            self.attempt = key
            self.previous = None
            self.force_drop_step = None
        force = np.asarray(observation["observation.force"], dtype=float)
        pads = force[12:14]
        if self.recovery is not None:
            return self.recover_step(observation, pads)
        magnitude = float(np.linalg.norm(force[:3]))
        previous = self.previous
        self.previous = (control.total_steps, magnitude)
        if (previous is not None and control.total_steps == previous[0] + 1
                and previous[1] - magnitude >= self.FORCE_DROP_N):
            self.force_drop_step = control.total_steps
        if (self.force_drop_step is not None
                and control.total_steps - self.force_drop_step <= self.contact_confirmation_steps
                and min(pads) >= self.MIN_CONFIRMING_PAD_N and max(pads) >= self.FINGER_CONTACT_N):
            if key in self.retried:
                return self.abandon("Placement contacted an obstacle again after its bounded retry")
            return self.begin(observation, pads)
        position = np.asarray(observation["observation.eef_pose"])[:3]
        error = position - np.asarray(target)
        if (0. < error[2] <= self.FINAL_DESCENT_ZONE_M and speed > self.FINAL_DESCENT_STEP_M
                and np.linalg.norm(error[:2]) <= self.FINAL_DESCENT_XY_TOLERANCE_M):
            speed = self.FINAL_DESCENT_STEP_M
            if key not in self.slowed:
                self.slowed.add(key)
                self.emit({
                    "event": "limit_final_placement_descent", "batch": key[0],
                    "motor": control.total_steps, "height_to_goal_m": float(error[2]),
                })
        return self.original(observation, target, rotation, speed, tolerance)
