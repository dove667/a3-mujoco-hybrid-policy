"""Stop widening after a measured release; cancel when contact returns."""

import numpy as np

JAW_STROKE_M = 0.085
CLEAR_PAD_FORCE_N = 0.12


class TactileReleaseLatch:
    def __init__(self, control, enabled, emit):
        self.control = control
        self.enabled = enabled
        self.emit = emit
        self.original_act = control.act
        self.batch = None
        self.latched = None
        self.original_goal = None
        self.original_gap = None
        self.disabled_batch = False
        control.act = self._act

    @staticmethod
    def public_sensors(observation):
        state = np.asarray(observation["observation.state"])
        force = np.asarray(observation["observation.force"])
        if state.ndim != 1 or force.ndim != 1 or len(state) < 8 or len(force) < 14:
            return None
        opening, pads = float(state[7]), force[12:14].astype(float)
        if not 0 <= opening <= 1 or not np.isfinite(pads).all():
            return None
        return opening, pads

    def _cancel(self, reason):
        control = self.control
        control._release_goal = self.original_goal
        control._stable = 0
        if control.current_report is not None:
            control.current_report.update(
                release_opening_goal=self.original_goal,
                release_gap_goal_m=self.original_gap,
            )
        self.emit(
            {
                "event": "tactile_release_latch_cancel",
                "controller_step": control.total_steps,
                "batch": control.batch_index,
                "reason": reason,
            }
        )
        self.latched = None
        self.disabled_batch = True

    def _before(self, observation):
        control = self.control
        if self.batch != control.batch_index:
            self.batch = control.batch_index
            self.latched = None
            self.original_goal = None
            self.disabled_batch = False
        if control.stage != "OPEN" or control._repairing:
            return
        sensors = self.public_sensors(observation)
        if self.latched is not None:
            if sensors is None or np.max(sensors[1]) >= CLEAR_PAD_FORCE_N:
                self._cancel("public fingertip contact returned or became unavailable")
            return
        report = control.current_report
        if (
            sensors is None
            or self.disabled_batch
            or control.batch_index < 1
            or not 1 <= control.count <= 5
            or not report
            or report.get("grasp_verified") is not True
        ):
            return
        opening, pads = sensors
        width = report.get("release_actual_width_m")
        gap = report.get("release_gap_goal_m")
        goal = control._release_goal
        if (
            width is None
            or gap is None
            or not np.isfinite([width, gap, goal]).all()
            or not 0.004 <= gap - width <= 0.008
            or np.max(pads) >= CLEAR_PAD_FORCE_N
            or goal - opening <= 0.001
        ):
            return
        width, gap, goal = float(width), float(gap), float(goal)
        actual_gap = gap - JAW_STROKE_M * (goal - opening)
        if actual_gap < width + 0.0005:
            return
        self.original_goal, self.original_gap = float(goal), float(gap)
        self.latched = opening
        control._release_goal = opening
        control.opening = opening
        control._stable = 0
        report.update(release_opening_goal=opening, release_gap_goal_m=actual_gap)
        self.emit(
            {
                "event": "tactile_release_latch",
                "controller_step": control.total_steps,
                "batch": control.batch_index,
                "public_pads_n": pads.tolist(),
                "public_eef_pose": np.asarray(
                    observation["observation.eef_pose"]
                ).tolist(),
                "public_force_n": np.asarray(observation["observation.force"]).tolist(),
                "public_opening": opening,
                "original_opening_goal": self.original_goal,
                "public_estimated_payload_width_m": width,
                "public_estimated_gap_m": actual_gap,
                "input_contract": "Public proprioception/contact and existing RGB-derived grasp report",
            }
        )

    def _act(self, observation, scene):
        if self.enabled:
            self._before(observation)
        return self.original_act(observation, scene)

    def restore(self):
        if self.control.act == self._act:
            self.control.act = self.original_act
