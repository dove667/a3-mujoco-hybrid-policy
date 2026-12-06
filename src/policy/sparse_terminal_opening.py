"""Increase opening after alignment for a visually supported terminal packet."""

import numpy as np

from combined_recovery_policy import CombinedRecoveryPolicy
from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from public_controller_readout import policy_controller
from variable_neural_geometry import packet_indices


OPENING_COMMAND_INCREMENT = .05


def terminal_packet(control, geometry):
    adapter = control.explicit_packet_adapter
    if len(control.slots) != 10 or adapter.initial_count != 0:
        return None
    presence, upright = geometry.presence, geometry.upright
    planned = [slot for op in adapter.operations for slot in op["source"]["indices"]]
    first = tuple(adapter.operations[0]["source"]["indices"])
    if (
        len(first) != 4 or first[-1] % 20 != 19
        or len(planned) != 10 or len(set(planned)) != 10
        or set(planned) != set(np.flatnonzero(presence >= .95))
        or min(upright[list(first)]) < .95
    ):
        return None
    return first


class SparseTerminalOpeningPolicy(CombinedRecoveryPolicy):
    opening_packet = None
    opening_recorded = False

    def start(self, observation):
        self.opening_packet = None
        self.opening_recorded = False
        super().start(observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if self.variable_branch and geometry is not None:
            self.opening_packet = terminal_packet(geometry.control, geometry)

    def act(self, observation, task=""):
        action = super().act(observation, task)
        if self.opening_packet is None:
            return action
        control = policy_controller(self)
        if (
            control is None or control.batch_index != 0
            or control.stage != "DESCEND"
            or packet_indices(control) != self.opening_packet
            or getattr(control, "_carrying_recovery", False)
            or any(control.ledger.get(key) for key in ("held_indices", "taken_indices", "extracted_candidate_indices"))
        ):
            return action

        wider = np.asarray(action).copy()
        earlier = float(wider[6])
        wider[6] = min(1.0, earlier + OPENING_COMMAND_INCREMENT)
        if not self.opening_recorded:
            self.opening_recorded = True
            self.emit_neural({
                "event": "increase_terminal_sparse_descent_opening",
                "source_indices": list(self.opening_packet),
                "first_phase": control.stage,
                "original_opening_command": earlier,
                "increased_opening_command": float(wider[6]),
            })
        return wider


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTerminalOpeningPolicy)
