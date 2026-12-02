"""Acquire one additional clear public source view after repeated same-packet failures."""

import numpy as np
import source_xy_policy as source_xy

from consistent_rim_policy import ConsistentRimDiagnostic
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from source_x_bound import grid_group_xy
from source_xy_prior import SourceXYPrior
from v10_leaves_17e0363838a9.two5_source1.e_source_view import SourceViewPlanner, source_evidence
from variable_neural_geometry import packet_indices


REJECTION = "local group remains unobserved after distinct near views"
CONTACT_LIMIT_N = 0.12
VIEW_ID = "late_same_packet_overview"
MAX_VIEW_STEPS = 80


class LateSourceOverview:
    def __init__(self, geometry, vision, emit):
        self.geometry = geometry
        self.control = geometry.control
        self.vision = vision
        self.emit = emit
        self.attempted = set()
        self.active = None
        self.planner = None
        self.original_act = self.control.act
        self.wrapper = self.act
        self.control.act = self.wrapper

    def restore(self):
        if self.control.act is not self.wrapper:
            raise ValueError("Another component replaced the same-packet source view")
        self.control.act = self.original_act

    def clear_hand(self, observation, scene):
        c = self.control
        pads = np.asarray(observation["observation.force"])[12:14]
        return (
            pads.shape == (2,) and np.isfinite(pads).all()
            and np.max(pads) < CONTACT_LIMIT_N and not observation.get("safety_stop", False)
            and (scene.get("held") or {}).get("currently_held") is not True
            and not getattr(c, "_carrying_recovery", False)
            and not any(c.ledger.get(field) for field in (
                "held_indices", "taken_indices", "extracted_candidate_indices",
            ))
        )

    def candidate(self, observation, scene):
        c = self.control
        if (c.stage != "SELECT" or c.current_report is not None
                or c.batch_index <= self.geometry.last_prediction_batch
                or c.remaining_steps < 300 or c._source_view_active_packet is not None
                or c._e_source_view_required or c._source_reassociation_pending is not None):
            return None
        ids = packet_indices(c)
        if (ids is None or ids in self.attempted or not c.completed_indices
                or set(ids).intersection(c.completed_indices)
                or not self.clear_hand(observation, scene)):
            return None
        reports = [report for report in c.batch_reports if report["batch_index"] == c.batch_index]
        if any(report.get("grasp_verified") for report in reports):
            return None
        rejections = sum(
            report.get("reason") == REJECTION and tuple(report.get("indices") or ()) == ids
            for report in reports
        )
        return ids if rejections >= 2 else None

    def plan(self, observation, scene, ids):
        c = self.control
        if (scene.get("source_box") or {}).get("center") is None:
            return None
        if self.planner is None:
            self.planner = SourceViewPlanner(self.vision)
        planner = self.planner
        start, rotation = c._snapshot_pose(observation)
        height = c.geometry.source_floor_z_m + c.geometry.source_bin_wall_height_m + 0.014
        if not np.isfinite(start).all() or start[2] < height:
            return None
        column, first = divmod(ids[0], 20)
        center = grid_group_xy(self.geometry.endpoints, column + 1, first, len(ids), 0.0088333333333333)
        rose = start + [0, 0, 0.04]
        goal = rose + [0, 0.08, 0]
        if np.linalg.norm(goal[:2] - center) < 0.06:
            return None
        opening = float(observation["observation.state"][7])
        waypoints = [
            dict(name=name, position=xyz, rotation=rotation, opening=opening,
                 carrying=False, box_key="source_box")
            for name, xyz in (("source_overview_rise", rose), ("source_overview_translate", goal))
        ]
        pathscene = {**scene, "path_scope": "empty_hand_observation"}
        protected = planner._protected(scene)
        sweep = planner.checker.check_path(observation, waypoints, None, pathscene, protected_objects=protected)
        if sweep["state"] != "feasible":
            return None
        ik = planner.ik.check_ik_path(
            observation, waypoints, position_tolerance_m=0.0025, rotation_tolerance_rad=0.07,
        )
        if ik["state"] != "reachable":
            return None
        actual = [dict(node, opening=opening, carrying=False, box_key="source_box")
                  for node in planner.ik.last_fk_path]
        if planner.checker.check_path(observation, actual, None, pathscene, protected_objects=protected)["state"] != "feasible":
            return None
        return {
            "view_id": VIEW_ID, "context_key": repr((c.batch_index, ids)), "issue": VIEW_ID,
            "evidence": source_evidence(scene, c.count), "goal": goal, "waypoints": waypoints,
        }

    def begin(self, plan, ids):
        c = self.control
        self.attempted.add(ids)
        self.active = {"ids": ids, "batch": c.batch_index, "start": c.total_steps, "goal": plan["goal"]}
        c._e_source_view_required = True
        c._source_view_active_packet = plan
        c._source_observe_waypoints = [(node["position"], node["rotation"]) for node in plan["waypoints"]]
        c._source_view_arrival_step = None
        c._source_view_stable_frames = 0
        c._event("source_reobserve", VIEW_ID)
        c._advance("SOURCE_OBSERVE")
        self.emit({
            "event": "start_late_same_packet_overview", "batch": c.batch_index,
            "slots": list(ids), "goal_xyz_m": plan["goal"].tolist(),
        })

    def reached(self, observation):
        c = self.control
        return (
            self.active is not None and c.stage == "SOURCE_OBSERVE"
            and not c._source_observe_waypoints
            and packet_indices(c) == self.active["ids"]
            and np.linalg.norm(np.asarray(observation["observation.eef_pose"])[:3] - self.active["goal"]) < 0.003
        )

    def act(self, observation, scene):
        c = self.control
        if self.active is None:
            ids = self.candidate(observation, scene)
            if ids is not None:
                plan = self.plan(observation, scene, ids)
                if plan is not None:
                    self.begin(plan, ids)
                else:
                    self.attempted.add(ids)
        if self.active is None:
            return self.original_act(observation, scene)
        if (not self.clear_hand(observation, scene)
                or packet_indices(c) != self.active["ids"]
                or c.total_steps - self.active["start"] >= MAX_VIEW_STEPS):
            c._source_view_active_packet = None
            c._source_observe_waypoints = []
            c._e_source_view_required = False
            c._start_source_recovery("same-packet overview lost clear-hand, own-plan or time support", carrying=False)
        if c.stage == "SOURCE_OBSERVE":
            scene = {**scene, "source_observation": c._source_view_active_packet}
        action = self.original_act(observation, scene)
        if c.stage != "SOURCE_OBSERVE":
            # Return to the original SELECT policy after this one additional view.
            c._source_view_active_packet = None
            c._source_observe_waypoints = []
            c._e_source_view_required = False
            self.emit({
                "event": "finish_late_same_packet_overview", "batch": self.active["batch"],
                "next_stage": c.stage, "refresh_accepted": self.geometry.last_prediction_batch == self.active["batch"],
            })
            self.active = None
        return action


class LateSourceOverviewDiagnostic(ConsistentRimDiagnostic):
    overview = None

    def start(self, observation):
        super().start(observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if (geometry is not None and len(geometry.control.slots) == 10
                and hasattr(geometry.control, "_source_view_active_packet")):
            self.overview = LateSourceOverview(geometry, self.inner.vision, self.emit_neural)

    def maybe_refresh_source(self, observation):
        hook = self.overview
        if hook is None or hook.active is None:
            return super().maybe_refresh_source(observation)
        if hook.reached(observation) and hook.clear_hand(observation, hook.control._scene):
            helper = hook.geometry
            presence = self.occupancy_reader.read(observation)
            posture = self.conditional_reader.read(observation)
            endpoints = self.occupancy_reader.last_endpoints
            if not np.array_equal(endpoints, self.conditional_reader.last_endpoints):
                raise ValueError("Public source readers disagree on the retained grid")
            if helper.refresh(observation, endpoints, presence, posture):
                source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
                self.preserve_refresh_rgb(observation, f"late-overview-b{hook.control.batch_index}")

    def detach_overview(self):
        if self.overview is not None:
            self.overview.restore()
            self.overview = None

    def reset(self, context):
        self.detach_overview()
        super().reset(context)

    def close(self):
        self.detach_overview()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(LateSourceOverviewDiagnostic)
