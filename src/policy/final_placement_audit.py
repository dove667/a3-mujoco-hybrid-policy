"""Observe a fixed-packet target again when its last release remains unverified."""

from public_controller_readout import policy_controller


def is_single_box_packet_plan(control):
    sizes = list(control.batch_sizes)
    if sizes not in ([5, 5], [5, 5, 5, 5]):
        return False
    adapter = getattr(control, "explicit_packet_adapter", None)
    if adapter is None:
        return True
    operations = adapter.operations
    columns = [0, 1] if len(sizes) == 2 else [0, 0, 1, 1]
    return (
        adapter.initial_count == 0
        and [item.get("count") for item in operations] == sizes
        and [item.get("target_column") for item in operations] == columns
        and all(item.get("target_index") == 0 for item in operations)
    )


class FinalPlacementAudit:
    target_audit_control = None

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.target_audit_control is not None:
            return action
        control = policy_controller(self)
        if control is None or not is_single_box_packet_plan(control):
            return action
        self.target_audit_control = control
        self.original_target_commit = control._commit
        self.final_target_views = 0
        self.final_target_repair = False
        control._commit = self.confirm_final_target
        return action

    def confirm_final_target(self, placement, verified=True):
        control = self.target_audit_control
        report = control.current_report or {}
        if (
            verified or control.batch_index != len(control.batch_sizes) - 1 or control.stage != "VERIFY"
            or report.get("count_verified") is not True or control.remaining_steps < 140
        ):
            return self.original_target_commit(placement, verified)
        release, opened, free = control._release_state(control._obs, control._scene)
        if release != "valid" or not opened or not free:
            return self.original_target_commit(placement, verified)

        state, candidate = control._placement_state(control._scene)
        if state == "invalid" and candidate.get("repairable") and not self.final_target_repair:
            self.final_target_repair = True
            control._start_target_repair(candidate)
            self.emit_neural({"event": "repair_observed_final_target_placement"})
            return
        if state == "unknown" and self.final_target_views < 2:
            self.final_target_views += 1
            control._start_target_observation("recheck the final placement from a distinct view")
            self.emit_neural({
                "event": "reobserve_unverified_final_target",
                "view": self.final_target_views,
            })
            return
        return self.original_target_commit(placement, verified)

    def restore_target_audit(self):
        if self.target_audit_control is not None:
            self.target_audit_control._commit = self.original_target_commit
            self.target_audit_control = None

    def reset(self, context):
        self.restore_target_audit()
        super().reset(context)

    def close(self):
        self.restore_target_audit()
        super().close()
