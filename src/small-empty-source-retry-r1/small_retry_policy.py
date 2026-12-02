"""Test safe empty-source retries in the publicly inferred small-capacity branch."""
import boundary_axis_policy as parent
from public_controller_readout import policy_controller
from small_empty_source_retry import SmallEmptySourceRetry


class SmallRetryDiagnostic(parent.LosslessTargetPoseDiagnostic):
    enable_small_retry = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if (not self.enable_small_retry or not self.started
                or self.events[0]["capacity"] != 10
                or getattr(self, "small_source_retry", None) is not None):
            return
        control = policy_controller(self)
        probability = next(
            (event["probability"] for event in self.events
             if event.get("event") == "initial_rgb_source_occupancy"), None)
        if control is None or probability is None:
            return
        self.small_source_retry = SmallEmptySourceRetry(
            control, probability, self.events.append)
        self.events.append({
            "event": "install_small_empty_source_retry", "motor_frame": self.steps,
            "input_contract": "Public inferred capacity, RGB source probabilities, own failures and contact/grasp history",
            "guards": "SELECT only; no carried or previously verified batch; both pads below0.12N; five-slot confirmed window",
        })

    def close(self):
        helper = getattr(self, "small_source_retry", None)
        if helper is not None:
            helper.restore()
            self.small_source_retry = None
        super().close()


def configured(enabled):
    SmallRetryDiagnostic.enable_small_retry = enabled
    parent.base.refine_target_regions = parent.boundary_refinement
    parent.base.unified.UNIFIED_PROMPT = "Fill in the box"
    policy = parent.base.proposal.make_policy(SmallRetryDiagnostic)
    parent.base.install_pose_hooks()
    return policy


def make_control():
    return configured(False)


def make_candidate():
    return configured(True)
