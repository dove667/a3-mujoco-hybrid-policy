"""Declare the actual Cartesian action contract of the distributed-source baseline."""

from unified_visual_capacity_diagnostics import UnifiedVisualCapacityDiagnostics


class UnifiedSourceWindowPolicy(UnifiedVisualCapacityDiagnostics):
    action_mode = "cartesian_delta"
