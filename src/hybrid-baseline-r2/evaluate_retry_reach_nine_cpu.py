"""Complete a recovered 9+1 episode with a bounded final-grasp reach."""

import json
from functools import partial

from bench_narrow_single_grasp import ExtendedLastCookieGrasp, OPENING
from complementary_batch_controller import HoldCommands
from evaluate_cpu import OnDemandBenchmark, evaluation
from evaluate_retry_nine_cpu import RetryingNineSchedule
from geometry_grasp_policy import MAX_PHASE_STEPS


class MeasuredReachGrasp(ExtendedLastCookieGrasp):
    max_goal_y = 0.415


class FinalReachSchedule(RetryingNineSchedule):
    def make_final_grasp(self):
        grasp = MeasuredReachGrasp(HoldCommands(self.env), "fast")
        grasp.bind_env(self.env)
        grasp.set_load(1)
        grasp.events = []
        grasp.reset_grasp()
        grasp.insert_opening = OPENING
        try:
            grasp.set_goal(self.final_goal)
        except ValueError:
            grasp.advance("learned", "final_grasp_reach_limit")
        print(json.dumps({"event": "final_grasp_goal", "xyz_m": self.final_goal.tolist(),
                          "max_y_m": grasp.max_goal_y, "accepted": grasp.goal is not None}), flush=True)
        return grasp


if __name__ == "__main__":
    evaluation.make_cookie_benchmark = OnDemandBenchmark
    evaluation.PlanPrefixPolicy = partial(evaluation.PlanPrefixPolicy, device="cpu")
    evaluation.pin_egl_device = lambda: {"renderer": "Mesa EGL", "camera_schedule": "on demand"}
    evaluation.NarrowSingleTransfer = FinalReachSchedule
    MAX_PHASE_STEPS["descend"] = 95
    evaluation.main()
