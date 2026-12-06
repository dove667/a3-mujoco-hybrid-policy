"""Anchor the grasp when stereo evidence replaces the first selected window."""

from evaluate_window_stereo_lateral import IntegratedWindowStereoLateral, StereoLateralAlignment


class ReplacementAnchor(StereoLateralAlignment):
    def select_groups(self):
        self.first_window = None
        super().select_groups()
        if self.plan and self.first_window == self.window_key(self.plan[0]):
            self.stereo_x = None

    @staticmethod
    def window_key(row):
        return row["column"], row["start"]

    def choose_visible_window(self, row):
        if self.first_window is None:
            self.first_window = self.window_key(row)
        return super().choose_visible_window(row)


class IntegratedWindowReplacementAnchor(IntegratedWindowStereoLateral):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = ReplacementAnchor(output=None, active_view=True)
        self.active.reset(self.context)
