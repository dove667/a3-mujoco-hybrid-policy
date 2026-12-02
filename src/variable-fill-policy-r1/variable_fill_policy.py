"""Run a variable-packet source fallback under the existing public visual policy."""

import copy
from dataclasses import replace

import numpy as np
import source_xy_policy as source_xy
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from dual_target_continuation import install_base_geometry_hook
from local_source_policy_r2 import LocalFast
from local_source_policy_r2 import make_local_fast as make_control
from multitarget_policy import configured
from source_xy_prior import SourceXYPrior
from v10_leaves_17e0363838a9.two5_source1.legacy.policy import VisualForcePolicy
from v10_leaves_17e0363838a9.two5_source1.legacy.rule_controller import RuleController
from variable_fill_gate import choose_variable_operations
from variable_packet_controller import install_packet_operations

__all__ = ["make_candidate", "make_control"]


class VariableTransfer:
    """Expose real controller state and action records to the existing diagnostics."""

    def __init__(self, raw, adapter):
        self.raw = raw
        self.adapter = adapter
        self.policy = self
        self.active = self
        self.controller = raw.controller
        self.vision = raw.vision
        self.trace = []

    def act(self, observation, task=""):
        previous = self.controller.stage
        action = self.raw.act(observation, task)
        row = {
            "step": len(self.trace),
            "phase": self.controller.stage,
            "batch": self.controller.batch_index,
            "action": np.asarray(action).tolist(),
        }
        if previous != self.controller.stage:
            scene = self.controller._scene or {}
            row["public_perception_at_transition"] = copy.deepcopy(
                {
                    key: scene.get(key)
                    for key in (
                        "group",
                        "held",
                        "held_count",
                        "placement",
                        "target_box",
                    )
                }
            )
        self.trace.append(row)
        return action

    @property
    def finished(self):
        return self.raw.finished

    @property
    def phase_name(self):
        return self.raw.phase_name

    def close(self):
        self.adapter.restore()
        self.raw.close()


class VariableFillDiagnostic(LocalFast):
    def reset(self, context):
        previous = getattr(self, "retired_inner", None)
        if previous is not None:
            self.close()
            self.inner = previous
        self.retired_inner = None
        self.variable_branch = False
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        capacity = self.events[0]["capacity"]
        name = "cookie_batch.yaml" if capacity == 10 else "cookie_2x10.yaml"
        nominal = RuleController(load_config(resource_root() / "configs" / name))
        probability = next(
            e["probability"]
            for e in self.events
            if e.get("event") == "initial_rgb_source_occupancy"
        )
        prediction = next(
            e["refined"]
            for e in self.events
            if e.get("event") == "initial_public_target_scene"
        )
        operations, reason = choose_variable_operations(
            nominal, probability, prediction
        )
        self.events.append(
            {
                "event": "public_variable_fill_gate",
                "enabled": operations is not None,
                "reason": reason,
                "capacity_from_RGB": capacity,
                "input_contract": "Public RGB capacity, source presence and target occupancy only",
            }
        )
        if operations is None:
            return
        raw = VisualForcePolicy("b")
        context = replace(
            self.context, task=f"Transfer {capacity} cookies into the target box."
        )
        raw.reset(context)
        adapter = install_packet_operations(
            raw.controller,
            operations,
            max_steps=6000 if capacity == 10 else 12000,
            emit=self.events.append,
        )
        auxiliary = getattr(self, "auxiliary", None)
        if auxiliary is not None:
            auxiliary.restore()
            self.auxiliary = None
        self.retired_inner = self.inner
        self.retired_inner.close()
        self.inner = VariableTransfer(raw, adapter)
        self.variable_branch = True
        source_xy.ACTIVE_PRIOR = SourceXYPrior(
            self.occupancy_reader.last_endpoints, probability
        )
        self.events.append(
            {
                "event": "start_public_variable_packet_transfer",
                "packet_counts": raw.controller.batch_sizes,
                "target_slots": sum(raw.controller.batch_sizes),
                "pose_source": "Existing public visual controller with learned source XY prior",
                "auxiliary_scope": "Five-cookie held-pose and geometry overlays inactive in this branch",
                "source_group_truth_used": False,
            }
        )

    def ensure_anchor(self):
        if getattr(self, "variable_branch", False):
            return
        super().ensure_anchor()


def make_candidate():
    install_base_geometry_hook()
    return configured(VariableFillDiagnostic)
