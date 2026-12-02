"""Take the extra stereo pose measurement only after the first window is replaced."""

from evaluate_window_stereo_first_group import StereoFirstGroup
from evaluate_window_stereo_replacement_anchor import IntegratedWindowReplacementAnchor, ReplacementAnchor
from read_stereo_window_center import observe_window_center
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class ReplacementAnchorOnChange(ReplacementAnchor):
    def select_groups(self):
        self.first_window = None
        self.stereo_x = None
        StereoFirstGroup.select_groups(self)
        if self.first_window is None or len(self.plan) != 2 or self.first_window == self.window_key(self.plan[0]):
            return
        row = self.plan[0]
        vision = VisionEstimator(self.view.config)
        vision.reset(self.context)
        self.stereo_x = observe_window_center(
            vision, self.source_observation, row["column"], row["start"],
        )


class IntegratedWindowReplacementAnchorR2(IntegratedWindowReplacementAnchor):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = ReplacementAnchorOnChange(output=None, active_view=True)
        self.active.reset(self.context)
