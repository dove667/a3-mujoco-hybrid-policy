"""Check the learned source pose against RGB before the first five-cookie grasp."""

import evaluate_integrated as evaluation
from evaluate_fast_hold_pinch import HoldFirstFive
from evaluate_scheduled_source_vision import RefinedSourceGoal


class FiveFirstRGB(RefinedSourceGoal):
    pass


class FiveFirstSourcePolicy(evaluation.IntegratedPolicy):
    def __init__(self, checkpoint, _device):
        super().__init__(checkpoint, "cpu")

    def build_policy(self, actor, task, column, first_grasp):
        branch = super().build_policy(actor, task, column, first_grasp)
        geometry = getattr(branch, "geometry", None)
        if isinstance(geometry, HoldFirstFive):
            estimator = FiveFirstRGB(branch.estimator, 5)
            branch.estimator = estimator
            geometry.source_estimator = estimator
        return branch

    def reset(self, context):
        super().reset(context)
        estimator = getattr(self.policy, "estimator", None)
        if isinstance(estimator, FiveFirstRGB):
            estimator.vision.reset(context)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = FiveFirstSourcePolicy
    evaluation.main()
