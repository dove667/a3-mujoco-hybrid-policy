"""Run sparse source recovery on top of the integrated tail and placement policy."""

from dual_target_continuation import install_base_geometry_hook
from integrated_tail_recovery import IntegratedTailRecovery
from multitarget_policy import configured
from sparse_singleton_descent import SparseSingletonDescent


class IntegratedSparseTailRecovery(SparseSingletonDescent, IntegratedTailRecovery):
    """Install the sparse source hooks after the inherited placement hooks."""

    def reset(self, context):
        self.restore_late_contact_recovery()
        super().reset(context)

    def close(self):
        self.restore_late_contact_recovery()
        super().close()


def make_candidate():
    install_base_geometry_hook()
    return configured(IntegratedSparseTailRecovery)
