"""Compose the public fill policy with source reassociation and 2 mm wall clearance."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from prefilled_wall_clearance_policy import PrefilledWallClearanceDiagnostic
from source_reassociation_policy import SourceReassociationDiagnostic


class Stable90Diagnostic(PrefilledWallClearanceDiagnostic, SourceReassociationDiagnostic):
    """Install the two small-box changes through the inherited start lifecycle."""


def make_candidate():
    install_base_geometry_hook()
    return configured(Stable90Diagnostic)
