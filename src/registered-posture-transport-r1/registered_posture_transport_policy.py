"""Combine registered first-packet posture with guarded 20 mm transport clearance."""

from dual_target_continuation import install_base_geometry_hook
from multitarget_policy import configured
from occupied_lane_transport_policy import OccupiedLaneTransport20
from registered_posture_policy import RegisteredPostureDiagnostic, make_candidate as make_control


class RegisteredPostureTransportDiagnostic(RegisteredPostureDiagnostic, OccupiedLaneTransport20):
    """Keep the same source posture hook in both arms of the comparison."""


def make_candidate():
    install_base_geometry_hook()
    return configured(RegisteredPostureTransportDiagnostic)
