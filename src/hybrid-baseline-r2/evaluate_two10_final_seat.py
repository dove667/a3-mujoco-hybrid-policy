"""Finish an aligned final set-down when public grip evidence contradicts a small RGB slip."""

import numpy as np

from evaluate_integrated_carry_release import CombinedTwo10Release, CombinedTwo10ReleaseHybrid, IntegratedCarryRelease


def corroborated_occupancy(occupancy, expected_count):
    readings = tuple((occupancy or {}).values())
    return (
        len(readings) == 2
        and all(
            reading.get("excludes_held") and not reading.get("occluded")
            and float(reading.get("confidence") or 0) >= 0.65
            and isinstance(reading.get("count"), int)
            for reading in readings
        )
        and sum(reading["count"] for reading in readings) == expected_count
    )


class GuardedFinalSeat(CombinedTwo10Release):
    def __init__(self, context):
        super().__init__(context)
        self.final_seat = None
        self.final_seat_started = False

    def estimate_with_anchor(self, observation, request):
        scene = super().estimate_with_anchor(observation, request)
        control = self.controller
        if control.stage != "PLACE" or control._placement_goal is None:
            self.final_seat = None
            return scene

        held = scene.get("held") or {}
        slip = float(held.get("slip_m") or 0)
        position, rotation = control._snapshot_pose(observation)
        target, desired_rotation = control._placement_goal
        error = position - target
        angle_cosine = float((np.trace(rotation.T @ desired_rotation) - 1) / 2)
        pads = control._touch(observation)
        opening = float(observation["observation.state"][7])
        generation = held.get("geometry_generation")

        if self.final_seat is not None:
            started, grasp_opening, grasp_generation = self.final_seat
            if (
                control.total_steps - started >= 30 or abs(opening - grasp_opening) > 0.0015
                or not 0.95 <= min(pads) <= max(pads) <= 2.35 or abs(pads[0] - pads[1]) > 0.35
                or slip > 0.010 or generation != grasp_generation
                or np.linalg.norm(error[:2]) > 0.003 or angle_cosine < np.cos(np.deg2rad(3))
            ):
                self.final_seat = None
                control._start_source_recovery("guarded final set-down lost stable support", carrying=True)
                return scene
            return {**scene, "held": {**held, "slip_m": min(slip, 0.003)}}

        box = control._target_box_reference or {}
        if (
            self.final_seat_started or control._repairing or control.batch_index != len(control.batch_sizes) - 1
            or control.count < 7 or control.phase_steps > 5 or control._slip_exceedances != 1
            or held.get("measurement_current") is not True or generation is None
            or held.get("measurement_id") in (None, control._last_slip_measurement)
            or not 0.004 < slip <= 0.006 or float(held.get("pose_confidence") or 0) < 0.6
            or held.get("count") != control.count or float(held.get("count_confidence") or 0) < 0.65
            or not box.get("anchor_confirmed") or not box.get("visible") or box.get("occluded")
            or float(box.get("confidence") or 0) < 0.68
            or not 0 < float(box.get("position_error_m") or 1) <= 0.006
            or not 0.045 <= error[2] <= 0.070 or np.linalg.norm(error[:2]) > 0.0025
            or angle_cosine < np.cos(np.deg2rad(2))
            or not corroborated_occupancy(scene.get("target_occupancy"), sum(control.batch_sizes[:-1]))
        ):
            return scene

        grip = self.descent_grip
        if (
            len(grip) < 4 or np.ptp([value for _, value, _ in grip]) > 0.0015
            or not all(index == control.batch_index and 1.1 <= min(force) <= max(force) <= 1.85
                       and abs(force[0] - force[1]) <= 0.20 for index, _, force in grip)
        ):
            return scene

        landing = position.copy()
        landing[2] = target[2] + 0.0015
        control._placement_goal = (landing, rotation.copy())
        control._slip_exceedances = 0
        self.final_seat = (control.total_steps, opening, generation)
        self.final_seat_started = True
        self.log("guarded_final_set_down", alarm_mm=1000 * slip, landing_m=landing.tolist())
        return {**scene, "held": {**held, "slip_m": 0.003}}


class IntegratedFinalSeat(IntegratedCarryRelease):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active, CombinedTwo10ReleaseHybrid):
            standard = self.active.active
            if isinstance(standard.controller, CombinedTwo10Release):
                standard.controller = GuardedFinalSeat(context)
                standard.policy = standard.controller
