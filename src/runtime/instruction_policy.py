"""Build an A3 policy from the natural-language instruction provided at reset."""

import os
import re
from pathlib import Path

from bench_narrow_single_grasp import NarrowSingleTransfer
from eval_shared_hybrid_2x10 import TwoViewTargetPolicy
from eval_unassisted_2x5 import SourceRecovery
from eval_visual_four_deposits_2x10 import FourTransferGrasp, FullPlanPolicy
from geometry_grasp_policy import MAX_PHASE_STEPS, GeometryGraspPolicy
from plan_adapter import first_grasp_from_instruction
from plan_prefix_policy import PlanPrefixPolicy
from scheduled_transfer_2x10 import ScheduledTransferGrasp
from visual_regrasp_goal import VisualRegraspGoal

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "second-regrasp-film"
TOTAL = re.compile(r"^\s*transfer\s+(10|20)\s+cookies\b", re.IGNORECASE)
COLUMN = re.compile(r"\bsource column\s+(\d+)\b", re.IGNORECASE)
DEFAULT_DESCENT_LIMIT = MAX_PHASE_STEPS["descend"]
DEFAULT_CLOSE_LIMIT = MAX_PHASE_STEPS["close"]


def resolve_instruction(text):
    match = TOTAL.match(text)
    if match is None:
        raise ValueError(f"Expected an A3 cookie transfer instruction: {text!r}")
    column = COLUMN.search(text)
    source_column = int(column[1]) if column else 1
    if match[1] == "10":
        return "2x5", source_column, 5
    return "2x10", source_column, first_grasp_from_instruction(text)


class InstructionPolicy:
    action_mode = "joint_position"

    def __init__(self, checkpoint, device, *, source_pose_2x5=None, target_pose_two_view=None):
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.source_pose_2x5 = source_pose_2x5 or ROOT / "source-group-probe/model.pt"
        self.target_pose_two_view = target_pose_two_view or ROOT / "target-pose-two-view-2x10/model.pt"
        self.policy = None

    def bind_env(self, env):
        self.env = env

    def reset(self, context):
        task, column, first_grasp = resolve_instruction(context.task)
        actor = PlanPrefixPolicy(self.checkpoint, task, 8, context.seed, False, device=self.device)
        self.policy = self.build_policy(actor, task, column, first_grasp)
        if hasattr(self.policy, "bind_env"):
            self.policy.bind_env(self.env)
        self.policy.reset(context)
        print(f"Instruction route: {task}, source column {column}, first grasp {first_grasp}, "
              f"policy {type(self.policy).__name__}", flush=True)

    def build_policy(self, actor, task, column, first_grasp):
        MAX_PHASE_STEPS["descend"] = 95 if task == "2x10" else DEFAULT_DESCENT_LIMIT
        MAX_PHASE_STEPS["close"] = 65 if task == "2x10" and first_grasp == 9 else DEFAULT_CLOSE_LIMIT
        if column != 1 or first_grasp < 2:
            return actor
        occupancy = SOURCE / "source-occupancy-seed-isolated-weights/current-lr-1e-03-step-0900.pt"
        if task == "2x5":
            estimator = VisualRegraspGoal(occupancy, self.source_pose_2x5, actor.device)
            geometry = GeometryGraspPolicy(actor, "fast")
            return SourceRecovery(actor, adapter=None, geometry=geometry, estimator=estimator)

        source_pose = SOURCE / "reset-pose-2x10-weights/lr-3e-04-step-0400.pt"
        estimator = VisualRegraspGoal(occupancy, source_pose, actor.device)
        target_pose = ROOT / "target-pose-probe-2x10/model.pt"
        if first_grasp == 5:
            return FullPlanPolicy(actor, FourTransferGrasp(actor, estimator), estimator, target_pose)
        if first_grasp == 9:
            geometry = NarrowSingleTransfer(actor, estimator, extended_reach=True)
        else:
            geometry = ScheduledTransferGrasp(actor, estimator, first_grasp)
        return TwoViewTargetPolicy(actor, geometry, estimator, target_pose, self.target_pose_two_view)

    @property
    def finished(self):
        return bool(getattr(self.policy, "finished", False))

    def act(self, observation, task=""):
        return self.policy.act(observation, task)


def make_policy():
    return InstructionPolicy(os.environ["A3_MOE_CHECKPOINT"], os.environ.get("A3_MOE_DEVICE", "cuda"))
