"""Reconcile stale release-time occupancy using the preceding visual handoff."""

import json
from collections import defaultdict

import numpy as np

from evaluate_joint_public_feedback import IntegratedPublicFeedback
from evaluate_public_fallback import RecordedVisualFallback


def complete_occupancy(entry):
    return (
        entry.get("coverage_complete")
        and entry.get("excludes_held")
        and entry.get("confidence", 0.0) >= 0.55
        and not entry.get("occluded")
    )


class ReleaseOccupancy:
    """Keep public occupancy evidence through the first completed delivery."""

    def __init__(self):
        self.empty_views = defaultdict(dict)
        self.released_count = None
        self.release_packets = set()
        self.releases = 0
        self.reconciled = None

    def observe(self, stage, scene):
        entries = scene.get("target_occupancy") or {}
        box = scene.get("target_box") or {}
        held = scene.get("held") or {}
        if stage == "PLACE" and self.releases == 0 and box.get("anchor_confirmed"):
            if held.get("currently_held") and held.get("pose_confidence", 0.0) >= 0.6:
                self.released_count = held.get("count")
        if stage in {"TRANSPORT", "PREPLACE_OBSERVE", "PLACE"} and self.releases == 0:
            for column, entry in entries.items():
                camera = entry.get("camera")
                if (box.get("anchor_confirmed") and complete_occupancy(entry)
                        and entry.get("count") == 0 and entry.get("bounds") is None and camera):
                    self.empty_views[column][camera] = entry
                elif complete_occupancy(entry) and entry.get("bounds") is not None:
                    self.empty_views.pop(column, None)
        if stage in {"OPEN", "RETRACT"} and self.releases == 1:
            for column, entry in entries.items():
                if entry.get("count") == 1 and entry.get("measurement_id") and not complete_occupancy(entry):
                    self.release_packets.add((column, entry["measurement_id"]))

    def protected_scene(self, scene):
        entries = scene.get("target_occupancy") or {}
        held = scene.get("held") or {}
        box = scene.get("target_box") or {}
        if (self.releases != 1 or not self.released_count or len(entries) != 2
                or not held.get("currently_held") or held.get("pose_confidence", 0.0) < 0.6
                or not box.get("anchor_confirmed")):
            return scene
        for column, suspect in entries.items():
            key = (column, suspect.get("measurement_id"))
            if (key not in self.release_packets or suspect.get("count") != 1
                    or complete_occupancy(suspect) or suspect.get("bounds") is None):
                continue
            views = self.empty_views.get(column, {})
            if {"front", "left_wrist"} - views.keys():
                continue
            other = next(entry for name, entry in entries.items() if name != column)
            if (not complete_occupancy(other) or other.get("bounds") is None
                    or other.get("count") != self.released_count
                    or other["measurement_step"] <= suspect["measurement_step"]):
                continue
            geometry_version = other.get("target_geometry_version")
            if not geometry_version or any(
                entry.get("target_geometry_version") != geometry_version for entry in views.values()
            ):
                continue
            center = np.asarray(box["center"], dtype=float)
            if any(np.linalg.norm(np.asarray(entry["box_center"]) - center) > 0.003
                   for entry in views.values()):
                continue
            empty = {
                **max(views.values(), key=lambda entry: entry["measurement_step"]),
                "evidence_source": "two complete empty views before one visually accounted delivery",
            }
            self.reconciled = {
                "candidate_packet": suspect["measurement_id"],
                "empty_views": {camera: entry["measurement_id"] for camera, entry in views.items()},
                "accounted_packet": other["measurement_id"],
                "accounted_count": self.released_count,
            }
            return {**scene, "target_occupancy": {**entries, column: empty}}
        return scene


class IntegratedReleaseOccupancy(IntegratedPublicFeedback):
    """Reconcile the occupancy input to the native CAD collision supervisor."""

    def reset(self, context):
        super().reset(context)
        fallback = self.policy
        if not isinstance(fallback, RecordedVisualFallback):
            return
        controller = fallback.policy.controller
        evidence = ReleaseOccupancy()
        act = controller.act
        objects = getattr(controller, "_d_objects", None)
        if objects is None:
            return
        logged_packets = set()

        def read_then_act(observation, scene):
            stage = controller.stage
            evidence.reconciled = None
            evidence.observe(stage, scene)
            command = act(observation, scene)
            if stage == "PLACE" and controller.stage == "OPEN":
                evidence.releases += 1
            if evidence.reconciled is not None:
                packet = evidence.reconciled["candidate_packet"]
                if packet not in logged_packets:
                    print(json.dumps({
                        "event": "release_occupancy_reconciled",
                        "step": len(fallback.trace),
                        **evidence.reconciled,
                    }), flush=True)
                    logged_packets.add(packet)
            return command

        def checked_objects(scene):
            return objects(evidence.protected_scene(scene))

        controller.act = read_then_act
        controller._d_objects = checked_objects
