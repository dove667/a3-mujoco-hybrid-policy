"""Route around an unreachable first source approach while preserving the visual grasp center."""

import json

import numpy as np

from evaluate_two5_adjacent_window_lane_clearance import (
    AdjacentWindowLaneClearance,
    IntegratedAdjacentWindowLaneClearance,
)
from v10_leaves_17e0363838a9.two5_inner.observation_path import PathFeasibility, PublicPathIK
from v10_leaves_17e0363838a9.two5_inner.rule_controller import PAD_OFFSET, _rotation


def choose_staged_approach(config, observation, scene, target, rotation, wrist_rotation):
    staging = np.asarray(target) + [0, 0, 0.05]
    geometry = config.cookie_transfer
    opening = float(observation["observation.state"][7])
    safety = PathFeasibility(config)
    ik = PublicPathIK(safety.model, config)
    original = [{"name": "original_staging", "position": staging, "rotation": rotation}]
    if ik.check_ik_path(observation, original)["state"] == "reachable":
        return None

    half = geometry.source_bin_half_size_m
    rim = geometry.source_wall_base_z_m + geometry.source_bin_wall_height_m
    protected = [{
        "object_id": "source_contents", "box_key": "source_box",
        "bounds_local": [[-half[0], half[0]], [-half[1], half[1]],
                         [geometry.source_floor_z_m, rim]],
    }]
    scoped = {**scene, "path_scope": "empty_hand_observation"}
    for degrees in (0, 5, -5, 10, -10, 15, -15):
        desired = _rotation("y", np.deg2rad(degrees)) @ rotation
        shift = (rotation - desired) @ PAD_OFFSET
        nodes = [
            dict(name=name, position=point, rotation=attitude, carrying=False,
                 opening=opening, box_key="source_box")
            for name, point, attitude in (
                ("translate_above_source", staging + shift, wrist_rotation),
                ("turn_above_source", staging + shift, desired),
                ("descend_to_approach_height", target + shift, desired),
            )
        ]
        if ik.check_ik_path(observation, nodes)["state"] != "reachable":
            continue
        if safety.check_path(observation, nodes, None, scoped, protected_objects=protected)["state"] == "feasible":
            return degrees, nodes, shift, desired
    return None


class ReachableFirstApproach(AdjacentWindowLaneClearance):
    def start_transfer(self):
        super().start_transfer()
        control = self.transfer.controller
        previous_act = control.act
        previous_servo = control._servo
        base_servo = type(control)._servo.__get__(control)
        current_scene = None
        checked = False
        path = []
        started = 0

        def keep_public_scene(observation, scene):
            nonlocal current_scene
            current_scene = scene
            return previous_act(observation, scene)

        def approach(observation, target, rotation, speed=0.004, tolerance=0.0025):
            nonlocal checked, path, started
            if control.stage != "APPROACH" or control.batch_index != 0:
                path.clear()
                return previous_servo(observation, target, rotation, speed, tolerance)
            if not checked:
                checked = True
                wrist, attitude = control._snapshot_pose(observation)
                needs_staging = wrist[2] - target[2] >= 0.065 and np.linalg.norm(wrist[:2] - target[:2]) >= 0.04
                if needs_staging and max(control._touch(observation)) < 0.15:
                    choice = choose_staged_approach(
                        self.view.config, observation, current_scene, target, rotation, attitude,
                    )
                    if choice is not None:
                        degrees, path, shift, desired = choice
                        started = control.total_steps
                        for key in ("_pick", "_preinsert", "_trial", "_high"):
                            setattr(control, key, getattr(control, key) + shift)
                        control._pick_rotation = desired
                        control._held_cookie_local = desired.T @ control._selected_rotation
                        control._group_offset = PAD_OFFSET - desired.T @ np.array([0.0, 0.0, 0.01])
                        print(json.dumps({
                            "event": "select_reachable_first_approach", "step": len(self.trace),
                            "pitch_delta_deg": degrees, "position_shift_m": shift.tolist(),
                        }), flush=True)
            if not path:
                return previous_servo(observation, target, rotation, speed, tolerance)
            if max(control._touch(observation)) >= 0.4 or control.total_steps - started >= 95:
                path.clear()
                control._start_source_recovery("prior contact or incomplete checked source approach")
                return control._hold(), False
            node = path[0]
            action, reached = base_servo(observation, node["position"], node["rotation"], 0.008, tolerance)
            if reached:
                print(json.dumps({"event": "reachable_approach_waypoint", "step": len(self.trace),
                                  "waypoint": node["name"]}), flush=True)
                path.pop(0)
                control._metric = None
                control._last_progress = control.total_steps
            return action, reached and not path

        control.act = keep_public_scene
        control._servo = approach


class IntegratedReachableFirstApproach(IntegratedAdjacentWindowLaneClearance):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = ReachableFirstApproach(output=None, active_view=True)
        self.active.reset(self.context)
