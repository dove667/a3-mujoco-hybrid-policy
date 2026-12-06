"""Retry a stalled source batch at a visibly clear tail before changing columns."""

import numpy as np
import source_xy_policy as source_xy

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from source_x_bound import grid_group_xy
from source_xy_prior import SourceXYPrior
from variable_neural_geometry import packet_indices
from controllers.two5_source1.e_source_view import SourceViewPlanner, source_evidence


ALIGNMENT_FAILURES = {
    "local group remains unobserved after distinct near views",
    "align_observe stopped making pose progress",
}
REQUIRED_FAILURES = 3
TAIL_REFRESH_VIEW = "tail_refresh_overview"
TAIL_VIEW_WINDOW_CLEARANCE_M = .075
SOURCE_SLOT_PITCH_M = .0088333333333333


def measure_tail_edge(group, slots, step):
    """Return a fresh five-row edge measurement that supports the fitted center."""
    edge = group.get("broad_measurement") or {}
    measurement_step = group.get("measurement_step")
    if (
        tuple(group.get("indices") or ()) != slots
        or measurement_step not in (step, step + 1)
        or edge.get("measurement_step") != measurement_step
        or not group.get("measurement_id") or not edge.get("measurement_id")
        or not float(group.get("confidence") or 0.) >= .15
        or not edge.get("observable") or not edge.get("outer_edge_observed")
        or edge.get("observed_rows", 0) < len(slots)
        or float(edge.get("confidence") or 0.) < .8
        or edge.get("uncertainty_m") is None
        or not 0. <= edge["uncertainty_m"] <= .0025
    ):
        return None
    fitted = np.asarray(group.get("center"), dtype=float)
    measured = np.asarray(edge.get("center_world"), dtype=float)
    if (
        fitted.shape != (3,) or measured.shape != (3,)
        or not np.isfinite(np.r_[fitted, measured]).all()
        or np.linalg.norm(fitted[:2] - measured[:2]) > .003
    ):
        return None
    return measurement_step, measured[:2]


def tail_view_position(pose, frontward, window_xy, height):
    target_xy = pose[:2] + .065 * frontward
    offset = target_xy - window_xy
    distance = np.linalg.norm(offset)
    if distance < TAIL_VIEW_WINDOW_CLEARANCE_M:
        direction = offset / distance if distance > 1e-6 else frontward
        target_xy = window_xy + TAIL_VIEW_WINDOW_CLEARANCE_M * direction
    return np.r_[target_xy, height]


def plan_tail_refresh(planner, observation, scene, endpoints, slots):
    """Find a clear empty-hand view outside the replacement window's refresh radius."""
    pose, rotation = planner.vision._eef_rotation(observation)
    pads = np.asarray(observation["observation.force"])[12:14]
    cross = endpoints[2:] - endpoints[:2]
    width = np.linalg.norm(cross)
    if (pads.shape != (2,) or not np.isfinite(np.r_[pads, pose, width]).all()
            or max(pads) >= .12 or width <= 0
            or (scene.get("held") or {}).get("currently_held") is True):
        return None
    frontward = np.array([cross[1], -cross[0]]) / width
    height = max(.86, float(pose[2]))
    column, start = divmod(slots[0], 20)
    window_xy = grid_group_xy(endpoints, column + 1, start, len(slots), SOURCE_SLOT_PITCH_M)
    target = tail_view_position(pose, frontward, window_xy, height)
    opening = float(np.asarray(observation["observation.state"])[7])
    options = dict(opening=opening, carrying=False, box_key="source_box")
    nodes = [
        dict(name="tail_refresh_rise", position=np.r_[pose[:2], height], rotation=rotation, **options),
        dict(name="tail_refresh_retreat", position=target, rotation=rotation, **options),
    ]
    scene = {**scene, "path_scope": "empty_hand_observation"}
    protected = planner._protected(scene)

    def feasible(path):
        return planner.checker.check_path(observation, path, None, scene, protected_objects=protected)["state"] == "feasible"

    if not feasible(nodes):
        return None
    ik = planner.ik.check_ik_path(observation, nodes, position_tolerance_m=.0025, rotation_tolerance_rad=.07)
    if ik["state"] != "reachable" or not feasible([{**node, **options} for node in planner.ik.last_fk_path]):
        return None
    return target, rotation, nodes


def choose_same_column_tail(source, initial, fresh, posture, reserved):
    """Prefer the nearest rearward five-piece window with two measured empty slots behind it."""
    signals = (initial, fresh, posture)
    if any(values.shape != (80,) or not np.isfinite(values).all() for values in signals):
        return None
    column = source["column"]
    base = (column - 1) * 20
    for start in range(source["start"] + 1, 14):
        indices = list(range(base + start, base + start + 5))
        tail = slice(indices[-1] + 1, indices[-1] + 3)
        if (reserved.intersection(indices) or min(initial[indices]) < .95
                or min(fresh[indices]) < .95 or min(posture[indices]) < .98
                or max(initial[tail]) > .05 or max(fresh[tail]) > .05):
            continue
        return {**source, "start": start, "indices": indices, "confidence": float(min(fresh[indices]))}
    return None


def reset_source_observation(control):
    control._alignment_geometry = None
    control._source_reassociation_pending = None
    control._e_source_view_required = True


def swap_reserved_sources(control, current, later):
    operations = control.explicit_packet_adapter.operations
    first, second = operations[current]["source"], operations[later]["source"]
    operations[current]["source"], operations[later]["source"] = second, first
    for index, source in ((current, second), (later, first)):
        control.batch_ledger[index].update(
            planned_indices=list(source["indices"]), state="planned", recovery_indices=[]
        )
        control._source_memory.pop(index, None)
    control.source_column = second["column"]
    reset_source_observation(control)


class DeferredSourceTrial(PlacementLedgerContinuityDiagnostic):
    tail_refresh_hook = None
    tail_refresh_geometry = None

    def start(self, observation):
        self.source_reorder_done = False
        self.last_source_reorder_check = None
        self.tail_refresh_accepted = None
        super().start(observation)

    def maybe_refresh_source(self, observation):
        self.maybe_reorder_source(observation)
        self.refresh_reached_tail(observation)
        super().maybe_refresh_source(observation)

    def install_tail_view(self, geometry):
        bridge = getattr(self, "source_view_bridge", None)
        if bridge is None or bridge.control is not geometry.control:
            return
        control = geometry.control
        planner = bridge.planner or SourceViewPlanner(bridge.vision)
        native = bridge.supply
        batch, slots = control.batch_index, packet_indices(control)
        considered = False
        previous_edge = None

        def supply(observation, scene):
            nonlocal considered, previous_edge
            if (
                self.tail_refresh_accepted == (batch, slots)
                and control.batch_index == batch and packet_indices(control) == slots
                and control.stage == "SELECT" and control._e_source_view_required
                and control._source_reassociation_pending is None
            ):
                pads = np.asarray(observation["observation.force"], dtype=float)[12:14]
                group = scene.get("group") or {}
                edge = measure_tail_edge(group, slots, control.total_steps)
                if (
                    edge is not None and pads.shape == (2,) and np.isfinite(pads).all()
                    and max(pads) < .12 and not (scene.get("held") or {}).get("currently_held")
                    and not observation.get("safety_stop")
                ):
                    earlier = previous_edge
                    previous_edge = edge
                    if (
                        earlier is not None and 0 < edge[0] - earlier[0] <= 50
                        and np.linalg.norm(edge[1] - earlier[1]) <= .002
                    ):
                        self.tail_refresh_accepted = None
                        control._e_source_view_required = False
                        self.emit_neural({
                            "event": "resume_tail_approach_after_repeated_public_edge",
                            "batch": batch, "slots": list(slots),
                            "measurement_steps": [earlier[0], edge[0]],
                            "center_xy_m": edge[1].tolist(),
                        })
                        return scene
            if (not considered and control.batch_index == batch and packet_indices(control) == slots
                    and control.stage == "SELECT" and control.phase_steps >= 12):
                considered = True
                route = plan_tail_refresh(planner, observation, scene, geometry.endpoints, slots)
                if route is not None:
                    target, rotation, nodes = route
                    self.tail_refresh_geometry = geometry
                    self.emit_neural({"event": "request_clear_tail_refresh_view", "batch": batch,
                                      "indices": list(slots), "waypoint_m": target.tolist()})
                    plan = {
                        "valid": True, "issue": "refresh replaced source from a clear high view",
                        "view_id": TAIL_REFRESH_VIEW, "context_key": repr((batch, slots)),
                        "evidence": source_evidence(scene, control.count),
                        "eef_position": target.tolist(), "eef_rotation": rotation.tolist(),
                        "waypoints": [{"position": node["position"].tolist(),
                                       "rotation": node["rotation"].tolist()} for node in nodes],
                    }
                    return {**scene, "source_observation": plan}
                self.emit_neural({"event": "decline_clear_tail_refresh_path", "batch": batch, "indices": list(slots)})
            return native(observation, scene)

        bridge.supply = supply
        self.tail_refresh_hook = bridge, supply

    def refresh_reached_tail(self, observation):
        geometry = self.tail_refresh_geometry
        if geometry is None:
            return
        control = geometry.control
        plan = control._source_view_active_packet or {}
        if (control.stage != "SOURCE_OBSERVE" or plan.get("view_id") != TAIL_REFRESH_VIEW
                or control._source_observe_waypoints):
            return
        self.tail_refresh_geometry = None
        presence = np.asarray(self.occupancy_reader.read(observation))
        posture = np.asarray(self.conditional_reader.read(observation))
        endpoints = self.occupancy_reader.last_endpoints
        accepted = False
        reason = "source grid differs"
        if (np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0., atol=1e-6)
                and np.allclose(endpoints, geometry.endpoints, rtol=0., atol=1e-6)):
            previous = geometry.last_prediction_batch
            geometry.last_prediction_batch = min(previous, control.batch_index - 1)
            try:
                accepted = geometry.refresh(observation, endpoints, presence, posture)
                reason = geometry.last_refresh_rejection
            finally:
                if not accepted:
                    geometry.last_prediction_batch = previous
            if accepted:
                source_xy.ACTIVE_PRIOR = SourceXYPrior(endpoints, presence)
                self.tail_refresh_accepted = control.batch_index, packet_indices(control)
        self.emit_neural({"event": "refresh_at_reached_source_tail_view", "batch": control.batch_index,
                          "accepted": accepted, "reason": reason})

    def restore_tail_view(self):
        if self.tail_refresh_hook is not None:
            bridge, wrapper = self.tail_refresh_hook
            if bridge.supply is not wrapper:
                raise RuntimeError("Another component replaced the tail observation hook")
            del bridge.supply
            self.tail_refresh_hook = None
        self.tail_refresh_geometry = None
        self.tail_refresh_accepted = None

    def reset(self, context):
        self.restore_tail_view()
        super().reset(context)

    def close(self):
        self.restore_tail_view()
        super().close()

    def maybe_reorder_source(self, observation):
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is None or self.source_reorder_done or geometry.active is not None:
            return

        control = geometry.control
        adapter = control.explicit_packet_adapter
        operations = adapter.operations
        batch = control.batch_index
        if (len(control.slots) != 20 or adapter.initial_count != 0
                or control.batch_sizes != [5, 5, 5, 5] or batch != 2
                or control.stage != "SELECT" or control.remaining_steps < 300
                or getattr(control, "_source_view_active_packet", None) is not None
                or getattr(control, "_carrying_recovery", False)):
            return

        current = packet_indices(control)
        later = operations[3]["source"]
        future = control.batch_ledger[3]
        if (current is None or current != tuple(operations[batch]["source"]["indices"])
                or len(current) != 5 or len(later["indices"]) != 5
                or later["column"] == operations[batch]["source"]["column"]
                or later["column"] in geometry.blocked_columns
                or future["attempts"] or future["state"] != "planned"
                or tuple(future["planned_indices"]) != tuple(later["indices"])
                or any(control.ledger.get(key) for key in (
                    "held_indices", "taken_indices", "extracted_candidate_indices",
                ))):
            return

        completed = set(control.completed_indices)
        if len(completed) != 10 or completed.intersection((*current, *later["indices"])):
            return
        reports = [r for r in control.batch_reports if r.get("batch_index") == batch]
        recent = reports[-REQUIRED_FAILURES:]
        if (len(recent) != REQUIRED_FAILURES
                or len({r.get("attempt") for r in recent}) != REQUIRED_FAILURES
                or any(tuple(r.get("indices", ())) != current
                       or r.get("reason") not in ALIGNMENT_FAILURES for r in recent)
                or any(r.get("grasp_verified") or r.get("count_verified") for r in reports)):
            return

        pads = np.asarray(observation["observation.force"])[12:14]
        wrist = np.asarray(observation["observation.eef_pose"])[:3]
        clearance = control.geometry.source_floor_z_m + control.geometry.source_bin_wall_height_m + .014
        xy = grid_group_xy(geometry.endpoints, later["column"], later["start"], 5, .0088333333333333)
        if (pads.shape != (2,) or wrist.shape != (3,)
                or not np.isfinite(np.r_[pads, wrist, xy]).all()
                or max(pads) >= .12 or wrist[2] < clearance
                or np.linalg.norm(wrist[:2] - xy) < .06):
            return

        check = batch, len(reports)
        if self.last_source_reorder_check == check:
            return
        self.last_source_reorder_check = check
        fresh = np.asarray(self.occupancy_reader.read(observation), dtype=float)
        posture = np.asarray(self.conditional_reader.read(observation), dtype=float)
        endpoints = self.occupancy_reader.last_endpoints
        if (np.allclose(endpoints, self.conditional_reader.last_endpoints, rtol=0, atol=1e-6)
                and np.allclose(endpoints, geometry.endpoints, rtol=0, atol=1e-6)):
            prior = operations[batch]["source"]
            reserved = completed | {slot for index, operation in enumerate(operations)
                                    if index != batch for slot in operation["source"]["indices"]}
            tail = choose_same_column_tail(prior, geometry.presence, fresh, posture, reserved)
            if tail is not None and tail["column"] not in geometry.blocked_columns:
                operations[batch]["source"] = tail
                control.source_column = tail["column"]
                control.ledger.update(planned_indices=tail["indices"].copy(),
                                      state="planned", recovery_indices=[])
                control._source_memory.pop(batch, None)
                reset_source_observation(control)
                self.source_reorder_done = True
                self.emit_neural({
                    "event": "move_to_confirmed_same_column_source_tail",
                    "batch": batch, "previous_indices": list(current),
                    "promoted_indices": tail["indices"], "fresh_presence_min": tail["confidence"],
                    "attempts": [row["attempt"] for row in recent],
                })
                self.install_tail_view(geometry)
                return
        indices = later["indices"]
        if (fresh.shape != (80,) or not np.isfinite(fresh[indices]).all()
                or min(fresh[indices]) < .95 or min(geometry.presence[indices]) < .95):
            self.emit_neural({"event": "reject_reserved_source_reorder", "batch": batch,
                              "reason": "future_window_not_confirmed_in_current_rgb"})
            return

        swap_reserved_sources(control, batch, 3)
        self.source_reorder_done = True
        self.emit_neural({
            "event": "reorder_equal_reserved_source_packets",
            "batch": batch,
            "deferred_indices": list(current),
            "promoted_indices": list(indices),
            "fresh_presence_min": float(min(fresh[indices])),
            "attempts": [r["attempt"] for r in recent],
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(DeferredSourceTrial)
