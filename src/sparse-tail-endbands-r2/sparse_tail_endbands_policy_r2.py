"""Pair the frozen tail-first policy with public end-band alignment."""

from dual_target_continuation import install_base_geometry_hook
from frozen_sparse_tail_start_policy import FrozenSparseTailStartDiagnostic
from multitarget_policy import configured
from sparse_tail_endbands_r2 import RetainedTailEndBands


class SparseTailEndBandsDiagnostic(FrozenSparseTailStartDiagnostic):
    tail_endbands = None

    def start(self, observation):
        super().start(observation)
        geometry = getattr(self, "variable_geometry_helper", None)
        if geometry is not None and len(geometry.control.slots) == 20:
            self.tail_endbands = RetainedTailEndBands(
                geometry, self.inner.vision, self.occupancy_reader, self.emit_neural,
            )

    def restore_tail_endbands(self):
        if self.tail_endbands is not None:
            self.tail_endbands.restore()
            self.tail_endbands = None

    def reset(self, context):
        self.restore_tail_endbands()
        super().reset(context)

    def close(self):
        self.restore_tail_endbands()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(SparseTailEndBandsDiagnostic)
