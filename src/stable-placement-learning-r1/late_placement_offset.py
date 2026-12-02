"""Select a bounded residual when the public final placement target is frozen."""

from placement_offset import PlacementOffsetHook


class LatePlacementOffsetHook(PlacementOffsetHook):
    """Keep the transport planner intact until it commits the final insert pose."""

    def __init__(self, control, choose, emit):
        def emit_late(event):
            emit(
                {
                    **event,
                    "decision_timing": "verified_frozen_target",
                    "target_frozen": bool(control._place_box_frozen),
                    "controller_stage": control.stage,
                }
            )

        super().__init__(control, choose, emit_late)

    def place_pose(self, scene, clearance=0.0):
        control = self.control
        if control.batch_index not in self.decisions:
            if (
                clearance
                or not control._place_box_frozen
                or control.stage not in {"TRANSPORT", "PLACE"}
            ):
                return self.original(scene, clearance)
        return super().place_pose(scene, clearance)
