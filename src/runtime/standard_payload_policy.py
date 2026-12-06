"""Extend the frozen learned payload pose to the small standard transfer branch."""

import os
from types import SimpleNamespace

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from reference_neural_held_pose import PublicGraspReference
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic
from target_instance_fallback_policy import make_candidate as make_parent
from variable_neural_payload import NominalNeuralPayload


class StandardPayloadDiagnostic(TargetInstanceFallbackDiagnostic):
    def restore_standard_payload(self):
        auxiliary = getattr(self, "standard_payload", None)
        if auxiliary is not None:
            if auxiliary.vision.estimate != auxiliary.estimate:
                raise ValueError("Another component replaced the standard payload vision hook")
            auxiliary.restore()
        self.standard_payload = None
        self.standard_payload_reference = None
        self.standard_payload_leaf = None

    def bind_standard_payload(self):
        if not self.standard_payload_eligible:
            return
        wrapper = getattr(self.inner, "policy", None) or getattr(self.inner, "active", None)
        leaf = getattr(wrapper, "transfer", wrapper)
        control = getattr(leaf, "controller", None)
        if control is None or getattr(leaf, "vision", None) is None:
            return
        if leaf is self.standard_payload_leaf:
            return
        self.restore_standard_payload()
        self.standard_payload_reference = PublicGraspReference()
        actor = SimpleNamespace(controller=control, policy=leaf)
        self.standard_payload = NominalNeuralPayload(
            actor, self.standard_payload_reference,
            os.environ["A3_REFERENCE_HELD_WEIGHTS"], self.emit_neural,
        )
        self.standard_payload_leaf = leaf
        self.emit_neural({
            "event": "install_public_standard_neural_payload",
            "controller_stage": control.stage,
            "scope": "Existing frozen RGB/public grasp-reference model and actual controller CAD",
        })

    def reset(self, context):
        self.restore_standard_payload()
        self.standard_payload_eligible = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        self.standard_payload = None
        self.standard_payload_reference = None
        self.standard_payload_leaf = None
        self.standard_payload_eligible = (
            not self.variable_branch and self.events[0]["capacity"] == 10
        )
        self.bind_standard_payload()
        self.emit_neural({
            "event": "declare_public_standard_neural_payload",
            "eligible": self.standard_payload_eligible,
            "enabled": self.standard_payload is not None,
            "unchanged": "Original count,visibility,bilateral force,opening and slip gates;large and variable branches unchanged",
        })

    def act(self, observation, task=""):
        if getattr(self, "started", False):
            self.bind_standard_payload()
        reference = getattr(self, "standard_payload_reference", None)
        if reference is not None:
            reference.before_action(observation)
        action = super().act(observation, task)
        self.bind_standard_payload()
        reference = self.standard_payload_reference
        if reference is not None:
            reference.after_action_selection(observation, self.standard_payload_leaf.controller.stage)
        return action

    def close(self):
        self.restore_standard_payload()
        super().close()


def make_control():
    return make_parent()


def make_candidate():
    install_base_geometry_hook()
    return configured(StandardPayloadDiagnostic)
