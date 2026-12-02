"""Keep source world coordinates while refreshing RGB presence and posture."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from retained_front_grid import FrontGridScope
from variable_geometry_policy import EnabledVariableGeometry
from variable_geometry_policy import make_candidate as make_control

__all__ = ["make_candidate", "make_control"]


class RetainedGridDiagnostic(EnabledVariableGeometry):
    def restore_front_grid_scopes(self):
        for scope in reversed(getattr(self, "front_grid_scopes", [])):
            scope.restore()
        self.front_grid_scopes = []

    def reset(self, context):
        self.restore_front_grid_scopes()
        super().reset(context)

    def start(self, observation):
        super().start(observation)
        if not self.variable_branch:
            return
        endpoints = self.variable_geometry_helper.endpoints.copy()
        self.front_grid_scopes = [
            FrontGridScope(reader, endpoints)
            for reader in (self.occupancy_reader, self.conditional_reader)
        ]
        self.emit_neural(
            {
                "event": "declare_public_retained_source_grid",
                "endpoints": endpoints.tolist(),
                "input_contract": "Initial public RGB world lattice, current front RGB patch content; no moving-wrist coordinate re-estimation",
                "presence_and_posture_models_unchanged": True,
                "freshness_guards_unchanged": True,
            }
        )

    def close(self):
        scopes = getattr(self, "front_grid_scopes", [])
        if scopes:
            self.emit_neural(
                {
                    "event": "final_public_retained_source_grid",
                    "current_front_patch_read_calls": [scope.calls for scope in scopes],
                }
            )
        self.restore_front_grid_scopes()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(RetainedGridDiagnostic)
