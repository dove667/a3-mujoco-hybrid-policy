"""Run the verified source and placement recoveries on one controller."""

from corroborated_source_posture import CorroboratedSourcePosture
from corroborated_source_tail import CorroboratedCrossColumnTail
from dual_box_clearance import DualBoxClearance
from dual_target_continuation import install_base_geometry_hook
from final_payload_alignment import FinalPayloadAlignment
from final_placement_audit import FinalPlacementAudit
from missing_terminal_source import MissingTerminalSource
from multitarget_policy import configured
from prefill_source_columns import PrefillSourceColumns
from sparse_retained_source_grid import SparseRetainedSourceGrid
from sparse_retained_singleton import SparseRetainedSingleton
from sparse_singleton_transport import SparseSingletonTransport
from sparse_three_grasp import SparseThreeGrasp
from standard_loaded_lift import StandardLoadedLift
from standard_source_continuation import StandardSourceContinuation
from terminal_interior_pair import TerminalInteriorPair
from terminal_sparse_pair_descent import TerminalSparsePairDescent
from tilted_terminal_window import TiltedTerminalWindow


class IntegratedDevelopmentRecovery(
    FinalPayloadAlignment,
    FinalPlacementAudit,
    CorroboratedSourcePosture,
    MissingTerminalSource,
    SparseThreeGrasp,
    SparseRetainedSingleton,
    TerminalInteriorPair,
    StandardSourceContinuation,
    StandardLoadedLift,
    PrefillSourceColumns,
    DualBoxClearance,
    CorroboratedCrossColumnTail,
    SparseSingletonTransport,
    SparseRetainedSourceGrid,
    TerminalSparsePairDescent,
    TiltedTerminalWindow,
):
    """Install the prefill servo last so it is restored before the base servo."""


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedDevelopmentRecovery)
