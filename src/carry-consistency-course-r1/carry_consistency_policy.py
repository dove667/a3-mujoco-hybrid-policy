"""Ablate commanded grip retention and tactile/visual pose consistency on small tasks."""

import source_xy_policy as xy
import upright_grid_policy as upright
from anchor_planning_policy import build_policy
from carry_consistency import CarryControlHooks
from final_action_recording import install_final_action_recording
from occupancy_planning_policy import PlannedSourceWindows,select_groups_with_rgb_fallback
from precontact_target_policy import VisionEstimator as LargeVision,fit_boxes_with_precontact_prior
from public_controller_readout import policy_controller


class GuardedUprightDiagnostic(upright.UprightXYDiagnostic):
    retain_opening=False
    filter_pose=False

    def reset(self,context):
        super().reset(context)
        self.carry_hooks=None

    def ensure_hooks(self):
        if not self.started or self.events[0]["capacity"]!=10:
            return
        control=policy_controller(self)
        if control is None:
            return
        old=getattr(self,"carry_hooks",None)
        if old is not None and old.control is control:
            return
        if old is not None:
            old.restore()
        self.carry_hooks=CarryControlHooks(
            control,lambda event:self.events.append(event),
            retain_opening=self.retain_opening,filter_pose=self.filter_pose,
        )

    def act(self,observation,task=""):
        self.ensure_hooks()
        action=super().act(observation,task)
        self.ensure_hooks()
        if getattr(self,"carry_hooks",None) is not None:
            self.carry_hooks.after_action()
        return action

    def close(self):
        if getattr(self,"carry_hooks",None) is not None:
            self.carry_hooks.restore()
            self.carry_hooks=None
        super().close()


class RetainedRecovery(GuardedUprightDiagnostic):
    retain_opening=True


class ConsistentPose(GuardedUprightDiagnostic):
    filter_pose=True


class CombinedGuards(GuardedUprightDiagnostic):
    retain_opening=True
    filter_pose=True


def make_policy(kind):
    xy.install_source_xy_hooks()
    upright.install_upright_hooks()
    PlannedSourceWindows.select_groups=select_groups_with_rgb_fallback
    LargeVision._fit_boxes=fit_boxes_with_precontact_prior
    return install_final_action_recording(build_policy(kind))


def make_retention():
    return make_policy(RetainedRecovery)


def make_pose_gate():
    return make_policy(ConsistentPose)


def make_combined():
    return make_policy(CombinedGuards)
