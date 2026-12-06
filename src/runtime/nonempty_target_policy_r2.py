"""Admit nonempty visual plans during the existing single-actor bootstrap."""

import variable_fill_policy as variable
import whole_packet_policy as whole
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from nonempty_target_plan import plan_nonempty_target
from target_instance_fallback_policy import TargetInstanceFallbackDiagnostic
from target_instance_fallback_policy import make_candidate as make_parent


class NonemptyTargetDiagnostic(TargetInstanceFallbackDiagnostic):
    def start(self, observation):
        previous_plan = whole.choose_whole_operations
        previous_install = variable.install_packet_operations
        initial_count = 0

        def choose(control, presence, scene, emit=None):
            nonlocal initial_count
            operations, count, reason = plan_nonempty_target(control, presence, scene)
            if operations is None:
                return previous_plan(control, presence, scene, emit)
            initial_count = count
            return operations, reason

        def install(control, operations, **kwargs):
            if initial_count:
                if kwargs.get("initial_occupied_count", 0) != 0:
                    raise ValueError("Bootstrap already supplied an initial target count")
                kwargs["initial_occupied_count"] = initial_count
            return previous_install(control, operations, **kwargs)

        # Native workers own one actor. Restore both aliases before any action is returned.
        whole.choose_whole_operations = choose
        variable.install_packet_operations = install
        try:
            super().start(observation)
        finally:
            whole.choose_whole_operations = previous_plan
            variable.install_packet_operations = previous_install
        self.emit_neural({
            "event": "declare_public_nonempty_target_plan",
            "enabled": initial_count > 0,
            "initial_occupied_count": initial_count,
            "scope": "Public confident per-slot occupancy and RGB capacity;fill remaining slots",
            "unchanged": "All weights,source/contact/slip guards and inherited variable-packet components",
        })


def make_control():
    return make_parent()


def make_candidate():
    install_base_geometry_hook()
    return configured(NonemptyTargetDiagnostic)
