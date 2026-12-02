"""Require independent, coherent public measurements before refining an anchor."""

import copy
import unittest

from public_target_refinement import StaticTargetRefinement


def box(candidate=(0.096, 0.1, 0.75), yaw=0.02, version="target0"):
    return {
        "center": [0.1, 0.1, 0.75],
        "yaw": 0.02,
        "confidence": 0.7,
        "position_error_m": 0.006,
        "anchor_confirmed": False,
        "geometry_version": version,
        "update_rejected": {"candidate_center": list(candidate), "candidate_yaw": yaw},
    }


class PublicTargetRefinementTests(unittest.TestCase):
    def test_duplicate_or_too_close_clock_does_not_confirm(self):
        tracker = StaticTargetRefinement()
        self.assertIsNone(tracker.observe(10, box()))
        self.assertIsNone(tracker.observe(10, box()))
        self.assertIsNone(tracker.observe(11, box()))
        self.assertIsNone(tracker.observe(14, box()))
        result = tracker.observe(15, box(candidate=(0.0961, 0.1, 0.75)))
        self.assertEqual(result["measurement_motors"], [10, 15])
        self.assertAlmostEqual(result["offset_world_m"][0], -0.001975)

    def test_outlier_yaw_does_not_become_evidence(self):
        tracker = StaticTargetRefinement()
        self.assertIsNone(tracker.observe(10, box(yaw=0.3)))
        self.assertIsNone(tracker.observe(20, box()))
        result = tracker.observe(24, box(candidate=(0.0961, 0.1, 0.75)))
        self.assertEqual(result["measurement_motors"], [20, 24])

    def test_new_geometry_cannot_reuse_old_evidence(self):
        tracker = StaticTargetRefinement()
        tracker.observe(10, box())
        self.assertIsNone(tracker.observe(20, box(version="target1")))
        self.assertIsNotNone(
            tracker.observe(24, box(candidate=(0.0961, 0.1, 0.75), version="target1"))
        )

    def test_large_or_inconsistent_candidate_is_rejected(self):
        tracker = StaticTargetRefinement()
        self.assertIsNone(tracker.observe(1, box(candidate=(0.08, 0.1, 0.75))))
        self.assertIsNone(tracker.observe(10, box()))
        self.assertIsNone(tracker.observe(14, box(candidate=(0.1, 0.096, 0.75))))

    def test_confirmed_anchor_and_nonfinite_candidate_are_not_refined(self):
        tracker = StaticTargetRefinement()
        confirmed = copy.deepcopy(box())
        confirmed["anchor_confirmed"] = True
        self.assertIsNone(tracker.observe(10, confirmed))
        self.assertIsNone(tracker.observe(20, box(candidate=(float("nan"), 0.1, 0.75))))


if __name__ == "__main__":
    unittest.main()
