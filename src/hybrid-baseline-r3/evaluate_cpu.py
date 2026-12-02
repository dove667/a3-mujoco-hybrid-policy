"""Run the native shared pipeline with on-demand Mesa RGB on the CPU."""

import json
from functools import partial

import eval_shared_hybrid_2x10 as evaluation
from camera_observation import OnDemandCameraPolicy
from geometry_grasp_policy import MAX_PHASE_STEPS


make_native_benchmark = evaluation.make_cookie_benchmark


class OnDemandBenchmark:
    def __init__(self, *args, **kwargs):
        self.runner = make_native_benchmark(*args, **kwargs)

    def create_env(self, *, render_cameras=False):
        return self.runner.create_env(render_cameras=False)

    def run_episode(self, policy, seed, *, env):
        wrapper = OnDemandCameraPolicy(policy, env)
        score = self.runner.run_episode(wrapper, seed, env=env)
        print(json.dumps({"seed": seed, "rgb_frames_rendered": wrapper.rendered_frames,
                          "native_steps": score.steps}), flush=True)
        return score


if __name__ == "__main__":
    evaluation.make_cookie_benchmark = OnDemandBenchmark
    evaluation.PlanPrefixPolicy = partial(evaluation.PlanPrefixPolicy, device="cpu")
    evaluation.pin_egl_device = lambda: {"renderer": "Mesa EGL", "camera_schedule": "on demand"}
    MAX_PHASE_STEPS["descend"] = 95
    evaluation.main()
