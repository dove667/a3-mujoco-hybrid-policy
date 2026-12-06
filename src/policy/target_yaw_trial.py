"""Use a public initial box angle when a provisional placement angle is an outlier."""

import math

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller


INITIAL_CENTER_SOURCE = "initial RGB prior before first placement contact"
MIN_DISAGREEMENT_RAD = math.radians(.5)
MAX_DISAGREEMENT_RAD = math.radians(6)


def initial_axis_for(reference, initial_yaw):
    if (reference.get("position_source") != INITIAL_CENTER_SOURCE
            or reference.get("anchor_confirmed") or reference.get("yaw") is None):
        return reference
    current = float(reference["yaw"])
    delta = (initial_yaw - current + math.pi / 2) % math.pi - math.pi / 2
    if not MIN_DISAGREEMENT_RAD <= abs(delta) <= MAX_DISAGREEMENT_RAD:
        return reference
    return {**reference, "yaw": current + delta, "yaw_source": "initial public RGB target instance"}


class TargetYawTrial(PlacementLedgerContinuityDiagnostic):
    yaw_hook = None
    yaw_scope_decided = False

    def allow_initial_yaw(self, control):
        return True

    def ensure_anchor(self):
        super().ensure_anchor()
        if self.yaw_scope_decided:
            return
        control = policy_controller(self)
        if control is None:
            return
        initial = next((
            row["refined"] for row in self.events if row.get("event") == "initial_public_target_scene"
        ), None)
        if initial is None:
            return
        self.yaw_scope_decided = True
        if self.variable_branch or initial["instance_count"] != 1 or len(control.slots) != 20:
            return
        target, = initial["instances"]
        occupancy = target["occupied_slot_probabilities"][:20]
        yaw = target.get("yaw_rad_mod_pi")
        if (target.get("axis_source") != "coarse_rgb_axis_for_near_square" or yaw is None
                or not math.isfinite(yaw) or len(occupancy) != 20
                or not all(score < .05 for score in occupancy)):
            return
        original = control._place_pose
        reported = set()

        def place_pose(scene, clearance=0.0):
            report = control.current_report or {}
            if control.stage != "TRANSPORT" or control._place_box_frozen or report.get("count_verified") is not True:
                return original(scene, clearance)
            candidate = scene["target_box"]
            reference = control._target_box_reference
            if candidate.get("anchor_confirmed") or (reference or {}).get("anchor_confirmed"):
                return original(scene, clearance)
            if not self.allow_initial_yaw(control):
                return original(scene, clearance)
            accepted = initial_axis_for(candidate, yaw)
            adjusted_reference = initial_axis_for(reference, yaw) if reference is not None else None
            changes = adjusted_reference is not reference or accepted is not candidate
            if changes:
                control._target_box_reference = adjusted_reference
                scene = {**scene, "target_box": accepted}
            result = original(scene, clearance)
            if changes and control.batch_index not in reported:
                latest = control._target_box_reference or {}
                if latest.get("yaw_source") == "initial public RGB target instance":
                    reported.add(control.batch_index)
                    self.emit_neural({
                        "event": "apply_public_initial_target_yaw", "batch": control.batch_index,
                        "yaw_rad": latest["yaw"], "motor": control.total_steps,
                    })
            return result

        control._place_pose = place_pose
        self.yaw_hook = (control, original, place_pose)
        self.emit_neural({"event": "enable_public_initial_target_yaw", "initial_yaw_rad": yaw})

    def restore_yaw_hook(self):
        if self.yaw_hook is None:
            return
        control, original, wrapper = self.yaw_hook
        if control._place_pose is not wrapper:
            raise RuntimeError("Another placement component replaced the target-yaw hook")
        control._place_pose = original
        self.yaw_hook = None

    def reset(self, context):
        self.restore_yaw_hook()
        self.yaw_scope_decided = False
        super().reset(context)

    def close(self):
        self.restore_yaw_hook()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(TargetYawTrial)
