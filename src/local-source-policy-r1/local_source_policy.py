"""Ablate learned local source presence and carrying translation independently."""

import os

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupancy_runtime import SourceOccupancyReader
from slot_presence_reader import SlotPresenceReader
from source_reader_override import SourceReaderOverride
from transport_step_cap_policy_r2 import TransportStepDiagnostic


class LocalSourceDiagnostic(TransportStepDiagnostic):
    enable_local_source_reader = False

    def reset(self, context):
        old = getattr(self, "source_reader_scope", None)
        if old is not None:
            old.restore()
        self.source_reader_scope = None
        pending = None
        if self.enable_local_source_reader:
            pending = SourceReaderOverride(
                SourceOccupancyReader,
                os.environ["A3_SOURCE_OCCUPANCY_WEIGHTS"],
                lambda: SlotPresenceReader(
                    os.environ["A3_SOURCE_SLOT_WEIGHTS"],
                    os.environ["A3_SOURCE_GRID_WEIGHTS"],
                ),
            )
            pending.install()
        success = False
        try:
            super().reset(context)
            success = True
        finally:
            if not success and pending is not None:
                pending.restore()
        self.source_reader_scope = pending
        self.local_source_declared = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if not self.started or getattr(self, "local_source_declared", False):
            return
        self.emit_neural(
            {
                "event": "declare_public_local_source_reader",
                "enabled": self.enable_local_source_reader,
                "backend": "shared_source_patch_v1"
                if self.enable_local_source_reader
                else "parent_R4",
                "input_contract": "Public RGB, frozen learned grid and nominal camera/CAD",
                "upright_reader_changed": False,
            }
        )
        self.local_source_declared = True

    def close(self):
        scope = getattr(self, "source_reader_scope", None)
        if scope is not None:
            self.emit_neural(
                {
                    "event": "final_public_local_source_reader",
                    "instances": scope.instances,
                    "read_calls": scope.reads,
                }
            )
            scope.restore()
            self.source_reader_scope = None
        super().close()


class ParentSlow(LocalSourceDiagnostic):
    enable_transport_step_cap = True


class LocalFast(LocalSourceDiagnostic):
    enable_local_source_reader = True


class LocalSlow(LocalFast):
    enable_transport_step_cap = True


def make_parent_fast():
    install_base_geometry_hook()
    return configured(LocalSourceDiagnostic)


def make_parent_slow():
    install_base_geometry_hook()
    return configured(ParentSlow)


def make_local_fast():
    install_base_geometry_hook()
    return configured(LocalFast)


def make_local_slow():
    install_base_geometry_hook()
    return configured(LocalSlow)
