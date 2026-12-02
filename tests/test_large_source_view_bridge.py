"""Reproduce the inherited large-box observation gate with the real controller."""

import copy
from types import SimpleNamespace

import numpy as np
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from public_source_view_bridge import PublicSourceViewBridge
from v10_leaves_17e0363838a9.two5_source1.legacy.policy import VisualForcePolicy
from v10_leaves_17e0363838a9.two5_source1.legacy.rule_controller import RuleController
from variable_packet_controller import install_packet_operations, nominal_target_grid


def setup():
    control = RuleController(load_config(resource_root() / "configs/cookie_2x10.yaml"))
    control.reset(SimpleNamespace(task="Transfer 20 cookies into the target box.", seed=0))
    grid = nominal_target_grid(control)
    operations = [{
        "count": 5, "source": {"column": 3, "start": 12, "indices": [52, 53, 54, 55, 56]},
        "target_index": 0, "target_column": 0, "target_rows": list(range(5)),
        "center_local": grid[0, :5].mean(0).tolist(),
    }]
    install_packet_operations(control, operations, max_steps=12000)
    assert control.is_2x10
    scene = {"group": {"center": [0.18, 0.35, 0.77], "confidence": 0, "indices": [52, 53, 54, 55, 56]}, "target_box": {"center": [0.1, 0.1, 0.75]}}
    state = np.zeros(16)
    state[7] = 1
    observation = {
        "observation.state": state, "observation.force": np.zeros(18),
        "observation.eef_pose": np.r_[0.1, 0.1, 0.9, 1, 0, 0, 0, 0.1, -0.25, 0.9, 1, 0, 0, 0],
    }
    return control, scene, observation


class Planner:
    def __init__(self):
        self.calls = 0

    def plan(self, observation, cameras, scene, request):
        self.calls += 1
        return {
            "valid": True, "view_id": "public-view", "measurement_id": "public-view:1",
            "eef_position": [0.18, 0.32, 0.95], "eef_rotation": np.eye(3).tolist(),
            "waypoints": [{"position": [0.18, 0.32, 0.95], "rotation": np.eye(3).tolist()}],
        }


class Vision:
    def __init__(self):
        self.camera_adjustments = {}

    def _robot_cameras(self, observation):
        return {"left_wrist": {}}

    def _v6_wrist_camera(self, camera, observation):
        return camera

    def _adjust_camera(self, camera, adjustment):
        return camera


def test_real_legacy_large_policy_never_calls_source_planner():
    control, scene, observation = setup()
    vision = Vision()
    vision.estimate = lambda obs, request: copy.deepcopy(scene)
    raw = VisualForcePolicy.__new__(VisualForcePolicy)
    raw.controller, raw.vision = control, vision
    raw.source_view_planner = raw.pretrial_planner = raw.trace = None
    raw.step = 0
    for _ in range(13):
        raw.act(observation)
    assert control.stage == "UNVERIFIED"
    assert raw.source_view_planner is None
    assert control.total_steps == 13


def test_bridge_supplies_plan_without_changing_capacity_flag_or_scene():
    control, scene, observation = setup()
    planner = Planner()
    events = []
    scope = PublicSourceViewBridge(control, Vision(), events.append, planner_factory=lambda vision, selected=planner: selected)
    for _ in range(13):
        control.act(observation, scene)
    assert control.stage == "SOURCE_OBSERVE"
    assert control.is_2x10
    assert "source_observation" not in scene
    assert planner.calls > 0
    assert events[-1]["valid"] is True
    scope.restore()


def test_existing_plan_or_payload_contact_prevents_extra_planning():
    for mode in ["existing", "contact", "held", "wrong_stage"]:
        control, scene, observation = setup()
        control.phase_steps = 11
        if mode == "existing":
            scene["source_observation"] = {"valid": False}
        elif mode == "contact":
            observation["observation.force"][12] = 1
        elif mode == "held":
            scene["held"] = {"currently_held": True}
        else:
            control.stage = "TRANSPORT"
        planner = Planner()
        scope = PublicSourceViewBridge(control, Vision(), lambda event: None, planner_factory=lambda vision, selected=planner: selected)
        scope.supply(observation, scene)
        assert planner.calls == 0
        scope.restore()


def test_non_packet_controller_keeps_existing_behavior():
    controller = SimpleNamespace(stage="SELECT", phase_steps=12, act=lambda *args: np.zeros(14))
    planner = Planner()
    scope = PublicSourceViewBridge(controller, Vision(), lambda event: None, planner_factory=lambda vision, selected=planner: selected)
    assert scope.supply({}, {}) == {}
    assert planner.calls == 0
    scope.restore()
