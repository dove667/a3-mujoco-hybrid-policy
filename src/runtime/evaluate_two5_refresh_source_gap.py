"""Try one new wrist view before probing with a stale, misaligned source gap."""

from evaluate_two5_first_load_recheck import FirstLoadRecheck, FirstLoadRecheckHybrid


class RefreshSourceGap(FirstLoadRecheck):
    def __init__(self, context):
        super().__init__(context)
        self.source_gap_refresh_used = False
        self.request_before_gap_refresh = self.controller._request_alignment_observation
        self.controller._request_alignment_observation = self.request_source_gap_refresh

    def request_source_gap_refresh(self, observation, scene):
        controller = self.controller
        local = scene.get("local_align") or {}
        group = scene.get("group") or {}
        if (
            self.source_gap_refresh_used or controller.batch_index != 0
            or controller._alignment_attempt_views != 2 or controller.remaining_steps < 120
            or max(controller._touch(observation)) >= 0.4
            or float(group.get("confidence") or 0) < 0.45
            or local.get("measurement_source") != "retained_world_gap_geometry"
            or float(local.get("confidence") or 0) < 0.6
            or int(local.get("age_steps") or 0) < 8
            or float(local.get("relative_error_m") or 0) < 0.003
        ):
            return self.request_before_gap_refresh(observation, scene)

        self.source_gap_refresh_used = True
        self.log("source_gap_refresh_before_probe", age_steps=local["age_steps"],
                 along_row_error_mm=1000 * local["relative_error_m"])
        controller._alignment_attempt_views -= 1
        try:
            return self.request_before_gap_refresh(observation, scene)
        finally:
            controller._alignment_attempt_views = 2


class RefreshSourceGapHybrid(FirstLoadRecheckHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.controller, FirstLoadRecheck):
            self.close()
            self.controller = RefreshSourceGap(context)
            self.policy = self.controller
