"""Compare the original controller with a teacher-fitted 2×5 first-column release point."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import eval_fast_two_view_deposit_2x5 as place_policy
from evaluate_unified_candidate import main as evaluate_unified


class TeacherRelease(place_policy.FastFullColumnDeposit):
    opening_pose_local = None

    def __init__(self, env, target_pose, observation, column):
        super().__init__(env, target_pose, observation, column)
        x, y, yaw = target_pose
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        origin = np.array([x, y, env.config.cookie_transfer.target_bin_world_position_m[2]])
        release = origin + rotation @ self.opening_pose_local
        delta = release - self.place
        self.place += delta
        self.above += delta
        self.retreat += delta
        print(json.dumps({"event": "teacher_first_column_release", "xyz_m": release.tolist(),
                          "delta_mm": (1000 * delta).tolist()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    args, remaining = parser.parse_known_args()
    if args.prior is not None:
        prior = json.loads(args.prior.read_text())
        TeacherRelease.opening_pose_local = np.asarray(prior["first_column_release_xyz_m"])
        if TeacherRelease.opening_pose_local.shape != (3,) or not np.isfinite(TeacherRelease.opening_pose_local).all():
            raise ValueError("Invalid release prior")
        # This evaluation worker changes only the first-column controller.
        place_policy.FastFullColumnDeposit = TeacherRelease
    sys.argv[1:] = remaining
    evaluate_unified()


if __name__ == "__main__":
    main()
