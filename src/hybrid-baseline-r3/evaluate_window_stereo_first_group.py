"""Replace an unsupported first source window only with a close two-camera match."""

import json

from evaluate_window_source_attitude_r3 import IntegratedWindowSourceAttitude, SourceAttitudeWindow
from project_source_window_stereo import window_stereo
from rank_two_view_source_windows import two_views_agree
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator


class StereoFirstGroup(SourceAttitudeWindow):
    def act(self, observation, task=""):
        if self.transfer is not None:
            return super().act(observation, task)
        self.source_observation = observation
        try:
            return super().act(observation, task)
        finally:
            self.source_observation = None

    def choose_visible_window(self, row):
        vision = VisionEstimator(self.view.config)
        vision.reset(self.context)
        return window_stereo(vision, self.source_observation, row["column"], row["start"])

    @staticmethod
    def geometry_confirmed(measurement):
        return measurement is not None and measurement[0] <= 1.8 and measurement[1] <= 2.5

    def select_groups(self):
        super().select_groups()
        lateral = self.view.modified_views.get("lateral")
        if lateral is None or len(self.plan) != 2:
            return
        first = self.plan[0]
        previous = self.choose_visible_window(first)
        if self.geometry_confirmed(previous):
            return
        options = []
        for row in lateral["readings"]:
            if (
                row["column"] != first["column"] or not 0 < abs(row["start"] - first["start"]) <= 2
                or not two_views_agree(row)
            ):
                continue
            measurement = self.choose_visible_window(row)
            if self.geometry_confirmed(measurement):
                options.append((measurement[0], abs(row["start"] - first["start"]), row["start"], row))
        if not options:
            return
        chosen = min(options, key=lambda option: option[:3])[-1]
        self.plan[0] = chosen
        print(json.dumps({"event": "replace_first_window_with_stereo", "column": first["column"],
                          "original_start": first["start"], "chosen_start": chosen["start"]}), flush=True)


class IntegratedWindowStereoFirstGroup(IntegratedWindowSourceAttitude):
    def start_window_transfer(self):
        self.close()
        self.try_full_column = False
        self.active = StereoFirstGroup(output=None, active_view=True)
        self.active.reset(self.context)
