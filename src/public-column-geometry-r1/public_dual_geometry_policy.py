"""Ablate source-adjacency offsets while keeping the first-inset suppression."""

import column_clearance_policy as parent
from dual_target_continuation import extend_source_groups, install_base_geometry_hook
from multitarget_policy import configured
from public_dual_geometry import scope_nominal_dual_start


class NominalDualDiagnostic(parent.EnabledColumnClearanceDiagnostic):
    enable_nominal_dual_geometry = False

    def reset(self, context):
        self.nominal_start_wrapped = False
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.enable_nominal_dual_geometry
            or self.nominal_start_wrapped
            or getattr(self, "multitarget_schedule", None) is None
        ):
            return
        active = getattr(self.inner, "active", None)
        if active is None:
            return

        def eligible():
            probability = next(
                e["probability"]
                for e in self.events
                if e.get("event") == "initial_rgb_source_occupancy"
            )
            return extend_source_groups(active.plan, probability) is not None

        self.nominal_start_wrapped = scope_nominal_dual_start(
            active, eligible, self.events.append
        )


class EnabledNominalDualDiagnostic(NominalDualDiagnostic):
    enable_nominal_dual_geometry = True


def make_control():
    install_base_geometry_hook()
    return configured(NominalDualDiagnostic)


def make_candidate():
    install_base_geometry_hook()
    return configured(EnabledNominalDualDiagnostic)
