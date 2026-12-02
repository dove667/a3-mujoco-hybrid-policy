"""Use whole-packet ordering inside the retained-grid public visual system."""

import variable_fill_policy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from retained_grid_policy import RetainedGridDiagnostic
from retained_grid_policy import make_candidate as make_control
from whole_packet_operations import choose_whole_operations

__all__ = ["make_candidate", "make_control"]


class WholePacketDiagnostic(RetainedGridDiagnostic):
    def start(self, observation):
        original = variable_fill_policy.choose_variable_operations

        def choose(control, presence, scene):
            return choose_whole_operations(control, presence, scene, self.events.append)

        variable_fill_policy.choose_variable_operations = choose
        try:
            super().start(observation)
        finally:
            if variable_fill_policy.choose_variable_operations is not choose:
                raise ValueError("Variable planner changed during actor start")
            variable_fill_policy.choose_variable_operations = original


def make_candidate():
    install_base_geometry_hook()
    return configured(WholePacketDiagnostic)
