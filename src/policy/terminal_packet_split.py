"""Review and split a final source reservation while the gripper is empty."""

import copy
import json

import numpy as np

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from posture_ranked_source import ReviewedSourceRetryPolicy
from source_x_bound import grid_group_xy
from variable_packet_controller import _validated_operations, nominal_target_grid
from variable_source_packets import select_variable_packets
from controllers.two5_source1.e_source_view import SourceViewPlanner, _project
from controllers.two5_source1.geometry.perception import VisionEstimator


PITCH_M = .008833333333333
MINIMUM_BUDGET = 400
VIEW_STEP_LIMIT = 180


def released_source_indices(control, events, presence):
    """Read the source identities recorded when release and count were verified."""
    verified = {}
    for report in control.batch_reports:
        if (report.get("outcome") == "committed" and report.get("release_state") == "valid"
                and report.get("grasp_verified") is True and report.get("count_verified") is True
                and report.get("actual_opening_reached") is True
                and report.get("bilateral_contact_cleared") is True):
            verified[report["batch_index"]] = tuple(report["indices"])
    for row in events:
        if row.get("event") == "public_placement_ledger_continuity":
            indices = tuple(row["planned_indices"])
            if row["count"] == len(indices) and set(indices).issubset(row["completed_indices"]):
                verified[row["batch_index"]] = indices
    history = []
    used = set()
    for index, count in enumerate(control.batch_sizes[:control.batch_index]):
        indices = verified.get(index, ())
        if len(indices) != count:
            return None, f"missing verified source identities for batch {index}"
        if (len(set(indices)) != count or used.intersection(indices)
                or any(not 0 <= slot < len(presence) for slot in indices)):
            return None, f"duplicate or invalid source identities for batch {index}"
        if any(not np.isfinite(presence[slot]) or presence[slot] > .05 for slot in indices):
            return None, f"verified source identities still visible for batch {index}"
        used.update(indices)
        history.append(indices)
    return history, None


def source_packets(control, presence, previous_sources):
    """Use the remaining visible slots in the column that supplied the last batch."""
    last = previous_sources[-1]
    if len(last) != 5 or last[0] // 20 != last[-1] // 20:
        return []
    column = last[0] // 20
    scores = np.zeros(80)
    slots = slice(20 * column, 20 * (column + 1))
    scores[slots] = presence[slots]
    consumed = set(control.completed_indices) | {slot for packet in previous_sources for slot in packet}
    scores[list(consumed)] = 0
    packets = select_variable_packets(scores, control.count)
    return packets if len(packets) == 2 else []


def revised_operations(control, packets, previous_sources):
    """Keep previous destinations and use actual completed source identities."""
    adapter = control.explicit_packet_adapter
    operations = copy.deepcopy(adapter.operations)
    batch = control.batch_index
    final = operations[batch]
    rows = final["target_rows"]
    if len(rows) != sum(packet["count"] for packet in packets):
        raise ValueError("Split does not preserve the final target quantity")
    for operation, indices in zip(operations[:batch], previous_sources, strict=True):
        operation["source"].update(
            indices=list(indices), start=indices[0] % 20, column=indices[0] // 20 + 1,
        )
    grid = nominal_target_grid(control)
    replacements = []
    start = 0
    for packet in packets:
        count = packet["count"]
        destination = rows[start:start + count]
        center = grid[final["target_column"], destination].mean(axis=0)
        replacements.append({
            **final, "source": packet, "count": count, "target_rows": destination,
            "center_local": center.tolist(),
        })
        start += count
    return _validated_operations(control, operations[:batch] + replacements, adapter.initial_count)


def install_split(control, packets, operations, retry):
    """Replace the unstarted reservation without rewriting placement history."""
    batch = control.batch_index
    new_entries = []
    for index, packet in enumerate(packets, batch):
        entry = copy.deepcopy(control.ledger)
        entry.update(
            batch_index=index, planned_count=packet["count"], planned_indices=list(packet["indices"]),
            held_batch_association_interval=[0, packet["count"]],
        )
        new_entries.append(entry)
    control.explicit_packet_adapter.operations = operations
    control.batch_sizes = [op["count"] for op in operations]
    control.batch_ledger = control.batch_ledger[:batch] + new_entries
    control.source_column = packets[0]["column"]
    for index in range(batch, len(operations)):
        control._source_memory.pop(index, None)
        if retry is not None:
            retry.helper.selected.pop(index, None)
    control._alignment_geometry = None
    control._source_reassociation_pending = None


class PacketViewPlanner(SourceViewPlanner):
    def _regions(self, scene, request):
        return [region for region in super()._regions(scene, request)
                if region["name"] == "front_and_batch_end"]

    def _protected(self, scene):
        return [{**item, "box_key": "source_box"} for item in super()._protected(scene)]


class FinalPacketReview:
    def __init__(self, control, endpoints, packets, previous_sources, retry, emit):
        self.control = control
        self.endpoints = np.asarray(endpoints, dtype=float).copy()
        self.packets = packets
        self.previous_source_indices = {slot for packet in previous_sources for slot in packet}
        self.operations = revised_operations(control, packets, previous_sources)
        self.retry = retry
        self.emit = emit
        self.vision = VisionEstimator(control.config)
        self.vision.v9_source_contact_epoch = 0
        self.planner = PacketViewPlanner(self.vision)
        self.across = self.endpoints[2:] - self.endpoints[:2]
        self.across /= np.linalg.norm(self.across)
        self.along = np.array([-self.across[1], self.across[0]])
        self.index = 0
        self.age = 0
        self.route = None
        self.return_route = None
        self.captures = []
        self.opening = None
        self.original_act = control.act
        control.act = self.act

    def restore(self):
        if self.control.act == self.act:
            self.control.act = self.original_act

    def plan(self, observation, scene, packet):
        center = self.endpoints.reshape(2, 2).mean(axis=0) + self.along * (7.5 * PITCH_M)
        current_target = self.control._target_box_reference or scene.get("target_box")
        if not current_target or current_target.get("center") is None:
            return None
        first = grid_group_xy(self.endpoints, packet["column"], packet["start"], 1, PITCH_M)
        source = {
            "source_box": {"center": [*center, 0.], "yaw": float(np.arctan2(self.across[1], self.across[0]))},
            "source_frontier": {"frontier_center": [*first, self.vision.scene.cookie_model_z_m]},
            "target_box": current_target, "target_occupancy": scene.get("target_occupancy"),
            "held": {"currently_held": False},
        }
        request = {
            "stage": "SELECT", "source_column": packet["column"],
            "batch_index": self.control.batch_index, "source_start_index": packet["start"],
            "count": packet["count"], "source_view_required": True,
        }
        self.vision.step = self.control.total_steps
        cameras = self.vision._robot_cameras(observation)
        self.planner.reset()
        result = self.planner.plan(observation, cameras, source, request)
        if not result.get("valid"):
            self.emit({"event": "decline_final_packet_view_path", "source": packet,
                       "reason": result.get("reason")})
            return None
        nodes = [{**node, "opening": self.opening, "carrying": False, "box_key": "target_box"}
                 for node in result["waypoints"]]
        target = self.planner.checker.check_path(
            observation, nodes, None, {**source, "path_scope": "empty_hand_observation"},
            protected_objects=[],
        )
        if target["state"] != "feasible":
            self.emit({"event": "decline_final_packet_view_path", "source": packet,
                       "reason": target.get("reason", target["state"])})
            return None
        pose, rotation = self.control._snapshot_pose(observation)
        return (
            list(result["waypoints"]),
            list(reversed(result["waypoints"][:-1])) + [{"position": pose, "rotation": rotation}],
        )

    def capture(self, observation, packet):
        camera = self.vision._robot_cameras(observation)["left_wrist"]
        image = np.asarray(observation["observation.images.left_wrist"])
        color = self.vision._v6_color_mask(image)
        gripper, _ = self.vision._v6_gripper_silhouette(camera, image.shape)
        height, width = image.shape[:2]
        top = self.vision.scene.cookie_model_z_m + self.vision.cookie_half[2]
        adjacent = (packet["indices"][0] - 1, packet["indices"][-1] + 1)
        empty = [i for i in adjacent if i in self.previous_source_indices and i // 20 + 1 == packet["column"]]
        result = {}
        for slot in (*packet["indices"], *empty):
            center = grid_group_xy(self.endpoints, packet["column"], slot % 20, 1, PITCH_M)
            xy = [center + x * self.across + y * self.along
                  for x in np.linspace(-.015, .015, 31) for y in (-.0008, 0., .0008)]
            uv, depth = _project(np.column_stack((xy, np.full(len(xy), top))), camera, image.shape)
            cols, rows = np.rint(uv).astype(int).T
            in_frame = (depth > 0) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
            visible = in_frame.copy()
            visible[in_frame] = gripper[rows[in_frame], cols[in_frame]] == 0
            support = float(np.mean(color[rows[visible], cols[visible]] > 0)) if visible.any() else 0.
            result[slot] = [float(visible.mean()), support]
        confirmed = bool(empty) and all(
            coverage >= .85 and (support <= .12 if slot in empty else support >= .30)
            for slot, (coverage, support) in result.items()
        )
        return confirmed, result

    def finish(self, accepted):
        control = self.control
        packets = self.packets
        if accepted:
            operations = self.operations
            if [packet["count"] for packet in packets] == [1, 4]:
                # Fill the rear segment before its neighbor reduces descent clearance.
                packets = packets[::-1]
                operations = operations[:-2] + operations[-2:][::-1]
            install_split(control, packets, operations, self.retry)
        self.restore()
        control._metric = None
        control._last_progress = control.total_steps
        self.emit({
            "event": "finish_public_final_packet_review", "batch": control.batch_index,
            "accepted": accepted, "motions": self.age, "packets": packets,
        })
        return self.outbound_hold()

    def outbound_hold(self):
        action = self.control._hold()
        action[6] = 2 * self.opening - 1
        return action

    def act(self, observation, scene):
        control = self.control
        control.total_steps += 1
        control._obs, control._scene = observation, scene
        self.age += 1
        if self.opening is None:
            self.opening = float(observation["observation.state"][7])
        pads = control._touch(observation)
        if (not np.isfinite(pads).all() or max(pads) >= .12
                or self.age > VIEW_STEP_LIMIT or observation.get("safety_stop")):
            return self.finish(False)
        packet = self.packets[self.index]
        if self.route is None:
            planned = self.plan(observation, scene, packet)
            if planned is None:
                return self.finish(False)
            self.route, self.return_route = planned
        if self.route:
            waypoint = self.route[0]
            xyz = observation["observation.eef_pose"][:3]
            target = np.asarray(waypoint["position"])
            distance = np.linalg.norm(target - xyz)
            speed = .015 if xyz[2] >= target[2] - .003 and distance > .02 else .003
            action, reached = control._servo(observation, target, waypoint["rotation"], speed)
            action[6] = 2 * self.opening - 1
            if reached:
                self.route.pop(0)
            return action
        if self.return_route is not None:
            self.captures.append(self.capture(observation, packet))
            if len(self.captures) == 3:
                passed = all(ok for ok, _ in self.captures)
                self.emit({"event": "measure_public_final_source_packet", "source": packet,
                           "accepted": passed, "views": [data for _, data in self.captures]})
                self.route, self.return_route = self.return_route, None
            return self.outbound_hold()
        if not all(ok for ok, _ in self.captures):
            return self.finish(False)
        self.index += 1
        if self.index == len(self.packets):
            return self.finish(True)
        self.route = None
        self.captures.clear()
        return self.outbound_hold()


class TerminalPacketSplitPolicy(ReviewedSourceRetryPolicy):
    final_packet_review = None

    def allows_final_packet_review(self):
        return True

    def record_split_gate(self, event, **details):
        entry = {"event": event, **details}
        self.emit_neural(entry)
        print("TERMINAL_SPLIT_GATE " + json.dumps(entry, default=str), flush=True)

    def maybe_refresh_source(self, observation):
        if self.final_packet_review is not None:
            if self.final_packet_review.control.act != self.final_packet_review.act:
                super().maybe_refresh_source(observation)
            return
        super().maybe_refresh_source(observation)
        if not self.allows_final_packet_review():
            return
        helper = getattr(self, "variable_geometry_helper", None)
        if helper is None:
            return
        control = helper.control
        adapter = getattr(control, "explicit_packet_adapter", None)
        batch = control.batch_index
        event = next((row for row in reversed(self.events)
                      if row.get("event") == "reject_public_variable_source_refresh"
                      and row["batch"] == batch), None)
        if (event is None or event["motor_index"] != len(self.executed_actions)
                or event["reason"] != "planned_presence_or_posture_uncertain"):
            return
        if (adapter is None or adapter.initial_count or len(control.slots) != 20
                or control.count != 5 or batch < 1 or batch != len(adapter.operations) - 1
                or control.stage != "SELECT" or control.ledger["state"] != "planned"
                or control.ledger["attempts"] or control.current_report is not None
                or control.remaining_steps < MINIMUM_BUDGET or not helper.can_refresh(observation)):
            self.record_split_gate(
                "decline_public_final_packet_review", reason="controller_state", batch=batch,
                stage=control.stage, count=control.count, ledger_state=control.ledger["state"],
                attempts=control.ledger["attempts"], budget=control.remaining_steps,
            )
            return
        previous_sources, detail = released_source_indices(control, self.events, event["presence"])
        if not previous_sources:
            self.record_split_gate("decline_public_final_packet_review",
                                   reason="release_history", batch=batch, detail=detail)
            return
        packets = source_packets(control, event["presence"], previous_sources)
        if packets:
            self.final_packet_review = FinalPacketReview(
                control, event["endpoints"], packets, previous_sources,
                self.observation_retry, self.emit_neural,
            )
            self.record_split_gate("begin_public_final_packet_review", batch=batch,
                                   previous_source_indices=[list(indices) for indices in previous_sources],
                                   packets=packets)
        else:
            self.record_split_gate("decline_public_final_packet_review",
                                   reason="no_disjoint_split", batch=batch)

    def restore_final_packet_review(self):
        if self.final_packet_review is not None:
            self.final_packet_review.restore()
            self.final_packet_review = None

    def reset(self, context):
        self.restore_final_packet_review()
        super().reset(context)

    def close(self):
        self.restore_final_packet_review()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(TerminalPacketSplitPolicy)
