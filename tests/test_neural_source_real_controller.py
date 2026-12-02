"""Exercise takeover against the real freshly reset controller and nominal CAD."""

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from neural_source_geometry import NeuralSourceGeometry
from v10_leaves_17e0363838a9.two10_inner.rule_controller import RuleController


def test_first_near_alignment_without_any_prior_recovery():
    config = load_config(resource_root() / "configs/cookie_batch.yaml")
    control = RuleController(config)
    control.stage = "LOCAL_ALIGN"
    control._alignment_attempt_views = 2
    control.current_report = {}
    control._selected_center = np.array([0.19, 0.28, 0.7685])
    control.ledger["planned_indices"] = list(range(44, 49))
    control.source_column = 3
    control.set_budget(12000)
    assert not hasattr(control, "_carrying_recovery")
    events = []
    helper = NeuralSourceGeometry(
        control, [0.074, 0.25, 0.237, 0.25], np.ones(80), np.ones(80), events.append
    )
    observation = {
        "observation.force": np.zeros(18),
        "observation.state": np.r_[np.zeros(7), 1.0, np.zeros(7), 1.0],
        "observation.eef_pose": np.r_[
            0.19, 0.28, 0.85, 1.0, 0, 0, 0, 0.1, -0.25, 0.92, 1.0, 0, 0, 0
        ],
    }
    action = helper.local_align(
        observation, {"group": {"confidence": 0}, "local_align": {"valid": False}}
    )
    assert action.shape == (14,) and np.isfinite(action).all()
    assert events[0]["event"] == "begin_public_neural_source_geometry"
    assert not control.current_report["alignment_verified"]
    helper.restore()
