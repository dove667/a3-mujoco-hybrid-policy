"""Test public-instance destination routing without changing source or count rules."""
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import boundary_axis_policy as parent
from multitarget_schedule import select_schedule
from public_controller_readout import policy_controller


class MultiTargetDiagnostic(parent.LosslessTargetPoseDiagnostic):
    enable_multitarget = False

    def reset(self, context):
        self.multitarget_schedule = None
        self.routed_target = None
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        prediction = next(event["refined"] for event in self.events
                          if event.get("event") == "initial_public_target_scene")
        self.multitarget_schedule = select_schedule(
            prediction, self.events[0]["capacity"],
            minimum_separation_m=2 * min(config.cookie_transfer.target_bin_half_size_m))
        self.events.append({
            "event": "initial_public_multitarget_schedule",
            "eligible": self.multitarget_schedule is not None,
            "enabled": self.enable_multitarget,
            "schedule": self.multitarget_schedule,
            "scope": "Two public empty targets with predicted goal5, existing two five-cookie batches",
        })

    def ensure_anchor(self):
        super().ensure_anchor()
        schedule = getattr(self, "multitarget_schedule", None)
        if not self.enable_multitarget or schedule is None:
            return
        control = policy_controller(self)
        if control is None or list(control.batch_sizes) != schedule["planned_counts"]:
            return
        batch = min(control.batch_index, len(schedule["batch_target_indices"]) - 1)
        target = schedule["batch_target_indices"][batch]
        if target == self.routed_target:
            return
        proposal = schedule["targets"][target]

        def emit(event):
            self.events.append({**event, "motor_frame": self.steps, "target_instance": target})

        parent.base.ACTIVE = proposal, emit, set()
        # The next target is observed in its own frame; source state is retained.
        control._target_box_reference = None
        control._place_box_frozen = False
        self.routed_target = target
        self.events.append({
            "event": "assign_public_target_instance", "motor_frame": self.steps,
            "batch_index": control.batch_index, "target_instance": target,
            "proposal": proposal,
            "input_contract": "Initial public RGB instances and own controller batch progress",
        })


class EnabledMultiTargetDiagnostic(MultiTargetDiagnostic):
    enable_multitarget = True


def configured(kind):
    parent.base.refine_target_regions = parent.boundary_refinement
    parent.base.unified.UNIFIED_PROMPT = "Fill in the box"
    policy = parent.base.proposal.make_policy(kind)
    parent.base.install_pose_hooks()
    return policy


def make_control():
    return configured(MultiTargetDiagnostic)


def make_candidate():
    return configured(EnabledMultiTargetDiagnostic)
