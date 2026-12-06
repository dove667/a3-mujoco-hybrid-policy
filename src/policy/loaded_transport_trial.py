"""Raise a verified load before crossing an already occupied large target."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from placement_ledger_continuity_policy import PlacementLedgerContinuityDiagnostic
from public_controller_readout import policy_controller
from vertical_first_transport import VerticalFirstTransport


class OccupiedBoxTransport(VerticalFirstTransport):
    def entering_empty_column(self):
        control = self.control
        operations = control.explicit_packet_adapter.operations
        target_column = operations[control.batch_index]["target_column"]
        other_column_operations = {
            index for index, operation in enumerate(operations)
            if operation["target_column"] != target_column
        }
        released = {
            row["batch_index"] for row in control.batch_reports
            if 0 <= row["batch_index"] < control.batch_index
            and row.get("grasp_verified") is True
            and row.get("count_verified") is True
            and row.get("release_state") == "valid"
        }
        return bool(other_column_operations) and released == other_column_operations

    def payload_verified(self, report):
        if super().payload_verified(report):
            return True
        control = self.control
        operations = control.explicit_packet_adapter.operations
        verified_short_packet = (
            control.count in (2, 3, 4)
            and report.get("grasp_verified") is True
            and report.get("quantity_verified") is True
            and report.get("count_verified") is True
            and report.get("observed_held_count") == control.count
        )
        return verified_short_packet and (
            control.batch_index == len(operations) - 1 or self.entering_empty_column()
        )

    def eligible(self, report, pads):
        if not super().eligible(report, pads):
            return False
        if self.control.count in (2, 3, 4) and self.entering_empty_column():
            return True
        control = self.control
        operations = control.explicit_packet_adapter.operations
        released_columns = {
            operations[row["batch_index"]]["target_column"]
            for row in control.batch_reports
            if 0 <= row["batch_index"] < control.batch_index
            and row.get("grasp_verified") is True
            and row.get("count_verified") is True
            and row.get("release_state") == "valid"
        }
        return released_columns == {0, 1}

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        control = self.control
        report = control.current_report or {}
        key = control.batch_index, report.get("attempt")
        # The native view already changes wrist height. Resume the same clearance
        # plan when control returns to transport for this verified crossing.
        if (control.stage == "PREPLACE_OBSERVE" and self.active is not None
                and self.active["key"] == key and self.active["phase"] == "translate"
                and control.count in (2, 3, 4) and self.entering_empty_column()):
            return self.original_servo(observation, target, rotation, speed, tolerance)
        return super().servo(observation, target, rotation, speed, tolerance)

    def recover(self):
        control = self.control
        if callable(getattr(control, "_b2_begin", None)):
            return super().recover()
        self.interrupted.add(self.active["key"])
        self.active = None
        control._start_source_recovery("Loaded transport lost clearance", carrying=True)
        return control._hold(), False


class LoadedTransportTrial(PlacementLedgerContinuityDiagnostic):
    transport = None
    transport_type = OccupiedBoxTransport

    def start(self, observation):
        super().start(observation)
        control = policy_controller(self)
        adapter = getattr(control, "explicit_packet_adapter", None)
        if (self.variable_branch and adapter is not None
                and len(control.slots) == 20 and adapter.initial_count == 0):
            self.transport = self.transport_type(control, self.emit_neural)

    def restore_transport(self):
        if self.transport is not None:
            self.transport.restore()
            self.transport = None

    def reset(self, context):
        self.restore_transport()
        super().reset(context)

    def close(self):
        self.restore_transport()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(LoadedTransportTrial)
