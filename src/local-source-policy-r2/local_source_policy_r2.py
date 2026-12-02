"""Replace the already-constructed primary occupancy reader as well as later readers."""

import os

from dual_target_continuation import install_base_geometry_hook
from local_source_policy import LocalSourceDiagnostic
from multitarget_policy import configured
from slot_presence_reader import SlotPresenceReader


class CountedSlotReader(SlotPresenceReader):
    def __init__(self, checkpoint, grid_checkpoint):
        super().__init__(checkpoint, grid_checkpoint)
        self.read_calls = 0

    def read(self, observation):
        self.read_calls += 1
        return super().read(observation)


class ConstructorLocalDiagnostic(LocalSourceDiagnostic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_local_source_reader:
            # The parent creates this instance before reset, outside its hook.
            self.occupancy_reader = CountedSlotReader(
                os.environ["A3_SOURCE_SLOT_WEIGHTS"],
                os.environ["A3_SOURCE_GRID_WEIGHTS"],
            )

    def reset(self, context):
        super().reset(context)
        if self.enable_local_source_reader:
            if not isinstance(self.occupancy_reader, CountedSlotReader):
                raise ValueError(
                    "Primary local source reader was replaced during reset"
                )
            self.occupancy_reader.read_calls = 0

    def close(self):
        if self.enable_local_source_reader and getattr(self, "started", False):
            reader = getattr(self, "occupancy_reader", None)
            self.emit_neural(
                {
                    "event": "final_public_local_primary_reader",
                    "read_calls": getattr(reader, "read_calls", 0),
                }
            )
        super().close()


class ParentSlow(ConstructorLocalDiagnostic):
    enable_transport_step_cap = True


class LocalFast(ConstructorLocalDiagnostic):
    enable_local_source_reader = True


class LocalSlow(LocalFast):
    enable_transport_step_cap = True


def make_parent_fast():
    install_base_geometry_hook()
    return configured(ConstructorLocalDiagnostic)


def make_parent_slow():
    install_base_geometry_hook()
    return configured(ParentSlow)


def make_local_fast():
    install_base_geometry_hook()
    return configured(LocalFast)


def make_local_slow():
    install_base_geometry_hook()
    return configured(LocalSlow)
