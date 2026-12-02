"""Keep impossible cached pad gaps out of second-batch alignment."""

from evaluate_two5_outer_front_edge_view import FrontEdgeViewHybrid


def usable_cached_gap(scene):
    alignment = scene.get("local_align") or {}
    if alignment.get("measurement_source") == "retained_world_gap_geometry":
        gap = alignment.get("gap_width_m")
        # Match the existing live measurement's minimum pad clearance.
        if gap is None or not float(gap) > 0.001:
            return {**scene, "local_align": {}}
    return scene


class UsableCachedGapHybrid(FrontEdgeViewHybrid):
    def reset(self, context):
        super().reset(context)
        if self.view_search is None:
            return
        controller = self.view_search.controller
        align = controller._local_align

        def align_with_usable_gap(observation, scene):
            if controller.batch_index > 0:
                scene = usable_cached_gap(scene)
            return align(observation, scene)

        controller._local_align = align_with_usable_gap
