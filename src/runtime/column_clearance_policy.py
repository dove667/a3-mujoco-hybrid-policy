"""Test nominal column spacing under the same public dual-target continuation."""

import target_context_policy as parent
from column_clearance import preserve_first_column_goal
from multitarget_policy import configured


class ColumnClearanceDiagnostic(parent.EnabledTargetContextDiagnostic):
    enable_column_clearance = False

    def reset(self, context):
        self.column_clearance_installed = False
        super().reset(context)

    def ensure_anchor(self):
        super().ensure_anchor()
        if (
            not self.enable_column_clearance
            or not self.continuation_installed
            or self.column_clearance_installed
        ):
            return
        self.column_clearance_installed = preserve_first_column_goal(
            getattr(self.inner, "active", None), self.events.append
        )
        if not self.column_clearance_installed:
            raise ValueError("Public continuation has no compatible first inset owner")


class EnabledColumnClearanceDiagnostic(ColumnClearanceDiagnostic):
    enable_column_clearance = True


def make_control():
    parent.parent.install_base_geometry_hook()
    return configured(ColumnClearanceDiagnostic)


def make_candidate():
    parent.parent.install_base_geometry_hook()
    return configured(EnabledColumnClearanceDiagnostic)
