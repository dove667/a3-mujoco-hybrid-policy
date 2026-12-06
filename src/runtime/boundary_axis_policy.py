"""Compare one geometry-axis change with exact initial public images retained."""
import public_target_pose_policy as base
from boundary_axis_refinement import refine_target_regions as boundary_refinement
from initial_rgb_capture import save_public_initial_rgb
from target_scene_refinement import refine_target_regions as coarse_axis_refinement


class LosslessTargetPoseDiagnostic(base.EnabledTargetPoseDiagnostic):
    def start(self, observation):
        record = save_public_initial_rgb(observation, self.frames)
        super().start(observation)
        self.events.append({"event": "initial_public_rgb_lossless",
                            "images": record["images"], "motor_frame": self.steps})


def configured(refinement):
    # Each native case constructs its actor in a separate process.
    base.refine_target_regions = refinement
    base.unified.UNIFIED_PROMPT = "Fill in the box"
    policy = base.proposal.make_policy(LosslessTargetPoseDiagnostic)
    base.install_pose_hooks()
    return policy


def make_control():
    return configured(coarse_axis_refinement)


def make_candidate():
    return configured(boundary_refinement)
