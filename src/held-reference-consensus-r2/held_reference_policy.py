"""Pause carry motion briefly while a new visual geometry reference is confirmed."""

import numpy as np
import source_xy_policy as xy
import upright_grid_policy as upright
from anchor_planning_policy import build_policy
from final_action_recording import install_final_action_recording
from held_reference_consensus import HeldReferenceConsensus
from occupancy_planning_policy import PlannedSourceWindows, select_groups_with_rgb_fallback
from precontact_target_policy import VisionEstimator as LargeVision, fit_boxes_with_precontact_prior
from public_controller_readout import policy_controller

CARRY_STAGES = {"LIFT", "TRANSPORT", "PLACE", "INNER_TARGET_VIEW", "TRIAL_LIFT"}


class ConsensusDiagnostic(upright.UprightXYDiagnostic):
    def reset(self, context):
        super().reset(context)
        self.reference_hooks = None

    def ensure_reference_hooks(self):
        if not self.started or self.events[0]["capacity"] != 10:
            return
        actor = getattr(self.inner, "policy", None) or getattr(self.inner, "active", None)
        actor = getattr(actor, "transfer", actor)
        vision = getattr(actor, "vision", None)
        control = policy_controller(self)
        if vision is None or control is None:
            return
        if self.reference_hooks is not None:
            if self.reference_hooks[0] is vision:
                return
            self.restore_reference_hooks()
        manager = HeldReferenceConsensus(self.events.append)
        original_held = vision._v6_held_observation
        original_servo = control._servo

        def held_observation(observation, cameras, group, request, count, count_confidence):
            raw = original_held(observation, cameras, group, request, count, count_confidence)
            if str(request.get("stage", "")).upper() not in CARRY_STAGES:
                return raw
            held = manager.observe(
                raw, group_key=vision.selected_group_key,
                pads=observation["observation.force"][12:14],
                opening=observation["observation.state"][7],
            )
            if manager.reference is not None:
                vision.v6_held_reference = tuple(x.copy() for x in manager.reference)
            return held

        def servo(observation, target, rotation, speed=.004, tolerance=.0025):
            if manager.pending and control.stage in CARRY_STAGES:
                return control._hold(), False
            return original_servo(observation, target, rotation, speed, tolerance)

        vision._v6_held_observation = held_observation
        control._servo = servo
        self.reference_hooks = (vision, control, manager, original_held, original_servo)

    def restore_reference_hooks(self):
        if getattr(self, "reference_hooks", None) is not None:
            vision, control, _, original_held, original_servo = self.reference_hooks
            vision._v6_held_observation = original_held
            control._servo = original_servo
            self.reference_hooks = None

    def act(self, observation, task=""):
        self.ensure_reference_hooks()
        action = super().act(observation, task)
        self.ensure_reference_hooks()
        if self.reference_hooks is not None:
            _, control, manager, _, _ = self.reference_hooks
            if manager.pending and control.stage in CARRY_STAGES:
                action = np.asarray(action).copy()
                action[:6] = 0
                control._request_held_refresh = True
                if manager.advance_action():
                    self.events.append({
                        "event": "held_reference_consensus_timeout",
                        "key": manager.key, "wait_actions": manager.wait_actions,
                    })
                    control._start_source_recovery(
                        "same-model RGB held reference did not stabilize within12 actions",
                        carrying=True,
                    )
        return action

    def close(self):
        self.restore_reference_hooks()
        super().close()


def make_candidate():
    xy.install_source_xy_hooks()
    upright.install_upright_hooks()
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    return install_final_action_recording(build_policy(ConsensusDiagnostic))
