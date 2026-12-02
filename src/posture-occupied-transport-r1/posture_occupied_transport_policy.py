"""Keep the first-packet posture fix and add guarded occupied-lane clearance."""

from dual_target_continuation import install_base_geometry_hook
from first_packet_upright_policy import FirstPacketUprightDiagnostic, make_candidate as make_control
from multitarget_policy import configured
from occupied_lane_transport_policy import OccupiedLaneTransportDiagnostic


class PostureOccupiedTransportDiagnostic(FirstPacketUprightDiagnostic, OccupiedLaneTransportDiagnostic):
    """Reuse the independent source-posture and target-transport lifecycle hooks."""


def make_candidate():
    install_base_geometry_hook()
    return configured(PostureOccupiedTransportDiagnostic)
