"""Test public target-pose correction with the original combined source policy."""
import os

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root

import first_retry_policy as parent
import large_upright_policy as proposal
from precontact_target_policy import VisionEstimator as LargeVision
from public_target_pose import apply_target_pose, select_target_pose
from small_grid_policy import ORIGINAL_RESETS
from target_scene_refinement import PublicTargetSceneReader, refine_target_regions
import unified_visual_capacity_policy as unified
from v10_leaves_17e0363838a9.two5_source1.legacy.perception import VisionEstimator as NominalVision

ACTIVE = None
HOOKS_INSTALLED = False


def install_pose_hooks():
    global HOOKS_INSTALLED
    if HOOKS_INSTALLED:
        return
    for kind in (*ORIGINAL_RESETS, LargeVision):
        original = kind._fit_boxes

        def fit(vision, observation, cameras, original=original):
            boxes = original(vision, observation, cameras)
            if ACTIVE is None:
                return boxes
            pose, emit, logged = ACTIVE
            updated = apply_target_pose(boxes, pose)
            vision.v6_target_anchor = {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in updated["target_box"].items()
            }
            if id(vision) not in logged:
                logged.add(id(vision))
                emit({"event": "apply_public_target_pose",
                      "vision_class": type(vision).__module__, "proposal": pose})
            return updated

        kind._fit_boxes = fit
    HOOKS_INSTALLED = True


class TargetPoseDiagnostic(parent.FirstRetryDiagnostic):
    replace_x = True
    retry_first = True
    enable_public_pose = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_scene_reader = PublicTargetSceneReader(os.environ["A3_TARGET_SCENE_WEIGHTS"])

    def reset(self, context):
        global ACTIVE
        ACTIVE = None
        super().reset(context)

    def start(self, observation):
        global ACTIVE
        super().start(observation)
        config = load_config(resource_root() / "configs/cookie_batch.yaml")
        nominal = NominalVision(config)
        camera = nominal._robot_cameras(observation)["front"]
        coarse = self.target_scene_reader.read(observation)
        refined = refine_target_regions(
            observation["observation.images.front"], camera, coarse,
            config.cookie_transfer.target_bin_world_position_m[2]
            + config.cookie_transfer.target_bin_wall_height_m / 2,
        )
        selected = select_target_pose(refined, config.cookie_transfer.target_bin_world_position_m[:2])
        installed = self.enable_public_pose and selected is not None
        self.events.append({
            "event": "initial_public_target_scene", "coarse": coarse, "refined": refined,
            "selected_pose": selected, "installed": installed,
            "scope": "One publicly inferred target beyond old local search only; multi-target scheduling unchanged",
        })
        if installed:
            def emit(event):
                self.events.append({**event, "motor_frame": self.steps})
            ACTIVE = selected, emit, set()

    def close(self):
        global ACTIVE
        ACTIVE = None
        super().close()


class EnabledTargetPoseDiagnostic(TargetPoseDiagnostic):
    enable_public_pose = True


def make_control():
    unified.UNIFIED_PROMPT = "Fill in the box"
    policy = proposal.make_policy(TargetPoseDiagnostic)
    install_pose_hooks()
    return policy


def make_candidate():
    unified.UNIFIED_PROMPT = "Fill in the box"
    policy = proposal.make_policy(EnabledTargetPoseDiagnostic)
    install_pose_hooks()
    return policy
