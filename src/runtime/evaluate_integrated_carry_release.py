"""Compose the verified carry and placement branches behind one public instruction entry point."""

from evaluate_two10_early_descent_release import EarlyDescentRelease
from evaluate_two10_stalled_carry_release import StalledCarryRelease, StalledCarryReleaseHybrid
from evaluate_two5_refit_carry_recheck import RefitCarryRecheckHybrid
from evaluate_two_target_centered_release import CenteredTargetHybrid
from instruction_policy import resolve_instruction


class CombinedTwo10Release(StalledCarryRelease, EarlyDescentRelease):
    """Combine the checked descent and stalled-transport set-down paths."""

    def estimate_with_anchor(self, observation, request):
        if self.controller.batch_index in self.stalled_release_batches:
            self.elevated_batches.add(self.controller.batch_index)
        return super().estimate_with_anchor(observation, request)


class CombinedTwo10ReleaseHybrid(StalledCarryReleaseHybrid):
    def reset(self, context):
        super().reset(context)
        if isinstance(self.active.controller, StalledCarryRelease):
            self.active.controller = CombinedTwo10Release(context)
            self.active.policy = self.active.controller


class IntegratedCarryRelease(CenteredTargetHybrid):
    def reset(self, context):
        instruction = " ".join(context.task.casefold().split())
        if (
            not instruction.startswith(("transfer 10 cookies from source column ", "transfer 20 cookies from source column "))
            or "partially filled target box" in instruction
            or "two target boxes" in instruction
        ):
            super().reset(context)
            return

        task, _, _ = resolve_instruction(context.task)
        actor_type = RefitCarryRecheckHybrid if task == "2x5" else CombinedTwo10ReleaseHybrid
        self.close()
        self.active = actor_type(self.checkpoint, self.device)
        self.active.bind_env(self.env)
        self.active.reset(context)

    @property
    def policy(self):
        if isinstance(self.active, (RefitCarryRecheckHybrid, CombinedTwo10ReleaseHybrid)):
            return self.active.policy
        return super().policy
