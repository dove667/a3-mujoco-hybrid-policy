"""Test consistent small-branch recovery budgeting with or without source retry."""
import boundary_axis_policy as boundary
from controller_budget import controller_deadline
from public_controller_readout import policy_controller
from small_retry_policy import SmallRetryDiagnostic


class SyncedSmallDiagnostic(SmallRetryDiagnostic):
    enable_small_retry = False
    owned_small_action_horizon = 6000

    def reset(self, context):
        self.budget_logged_controller = None
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started or self.events[0]["capacity"] != 10:
            return
        control = policy_controller(self)
        if control is None:
            return
        original = control.max_steps
        deadline = controller_deadline(
            control.total_steps, self.steps, self.owned_small_action_horizon)
        if deadline > 0 and original != deadline:
            control.set_budget(deadline)
        if self.budget_logged_controller is not control:
            self.budget_logged_controller = control
            self.events.append({
                "event": "synchronize_owned_controller_budget", "motor_frame": self.steps,
                "public_inferred_capacity": self.events[0]["capacity"],
                "owned_action_horizon": self.owned_small_action_horizon,
                "previous_controller_deadline": original,
                "controller_deadline": control.max_steps,
                "controller_steps": control.total_steps,
                "owned_outer_steps": self.steps,
                "input_contract": "Own configured horizon, own public-capacity branch and own action clocks; no evaluator task or limit",
            })


class SyncedRetryDiagnostic(SyncedSmallDiagnostic):
    enable_small_retry = True


def configured(kind):
    boundary.base.refine_target_regions = boundary.boundary_refinement
    boundary.base.unified.UNIFIED_PROMPT = "Fill in the box"
    policy = boundary.base.proposal.make_policy(kind)
    boundary.base.install_pose_hooks()
    return policy


def make_budget():
    return configured(SyncedSmallDiagnostic)


def make_both():
    return configured(SyncedRetryDiagnostic)
