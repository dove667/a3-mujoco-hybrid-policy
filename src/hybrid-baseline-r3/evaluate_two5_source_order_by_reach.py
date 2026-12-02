"""Choose between observed source windows using the normal first-grasp waypoints."""

import json
from dataclasses import replace

import numpy as np

from evaluate_two5_reachable_first_approach import IntegratedReachableFirstApproach, ReachableFirstApproach
from v10_leaves_17e0363838a9.two5_inner.observation_path import PathFeasibility, PublicPathIK
from v10_leaves_17e0363838a9.two5_inner.policy import make_policy_b


def measure_first_waypoints(context, row, observation, safety, ik):
    column = row["column"]
    policy = make_policy_b()
    task = f"Transfer 10 cookies from source column {column} into the target box."
    policy.reset(replace(context, task=task))
    try:
        control = policy.controller
        request = {**control.perception_request(), "source_start_index": row["start"],
                   "planned_indices": row["indices"], "requested_indices": row["indices"]}
        scene = policy.vision.estimate(observation, request)
        group = scene.get("group") or {}
        if group.get("center") is None or float(group.get("confidence") or 0.0) < 0.45:
            return {"state": "unobserved"}

        views = {
            view["camera"] for view in row["views"]
            if view.get("state") == "present" and view.get("count_interval") == [5, 5]
        }
        up = np.asarray(group.get("rotation", np.eye(3)), dtype=float)[:, 2]
        lean = float(np.degrees(np.arctan2(up[1], max(up[2], 0.1))))
        if column == 1 and {"front", "left_wrist"} <= views and up[2] > 0 and abs(lean) >= 20:
            group = {**group, "tilt_verified": False}
        control._apply_group_geometry(group)

        wrist, _ = control._snapshot_pose(observation)
        high = control._high
        stage = wrist[2] - high[2] >= 0.065 and np.linalg.norm(wrist[:2] - high[:2]) >= 0.04
        points = [("staging", high + [0, 0, 0.05]), ("approach", high)] if stage else [("approach", high)]
        nodes = [
            dict(name=name, position=point, rotation=control._pick_rotation, carrying=False,
                 opening=float(observation["observation.state"][7]), box_key="source_box")
            for name, point in points
        ]
        reach = ik.check_ik_path(observation, nodes)
        if reach["state"] != "reachable":
            return {"state": reach["state"], "ik": reach}

        config = policy.vision.config.cookie_transfer
        half = config.source_bin_half_size_m
        rim = config.source_wall_base_z_m + config.source_bin_wall_height_m
        protected = [{
            "object_id": "source_contents", "box_key": "source_box",
            "bounds_local": [[-half[0], half[0]], [-half[1], half[1]],
                             [config.source_floor_z_m, rim]],
        }]
        cad = safety.check_path(
            observation, nodes, None, {**scene, "path_scope": "empty_hand_observation"},
            protected_objects=protected,
        )
        return {"state": "reachable" if cad["state"] == "feasible" else cad["state"],
                "cad": cad["state"], "ik": reach}
    finally:
        policy.close()


class SourceOrderByReach(ReachableFirstApproach):
    def select_groups(self):
        super().select_groups()
        if len(self.plan) != 2 or self.second_column_x is not None:
            return
        first, second = self.plan
        if first["column"] == second["column"]:
            return

        safety = PathFeasibility(self.view.config)
        ik = PublicPathIK(safety.model, self.view.config)
        measures = [measure_first_waypoints(self.context, first, self.source_observation, safety, ik)]
        swapped = False
        if measures[0]["state"] == "unreachable":
            measures.append(measure_first_waypoints(self.context, second, self.source_observation, safety, ik))
            if measures[1]["state"] == "reachable":
                self.plan.reverse()
                swapped = True
        print(json.dumps({
            "event": "order_source_windows_by_first_approach_reach",
            "original_groups": [[row["column"], row["start"]] for row in (first, second)],
            "waypoint_checks": measures, "swapped": swapped,
        }), flush=True)


class IntegratedSourceOrderByReach(IntegratedReachableFirstApproach):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = SourceOrderByReach(output=None, active_view=True)
        self.active.reset(self.context)
