"""Check that the joint candidate retains neural vision and adds only pose spacing."""

from types import SimpleNamespace

from joint_payload_spacing_policy import JointPayloadSpacingDiagnostic
from test_packet_placement_spacing import fixture
from variable_payload_policy import VariablePayloadDiagnostic


def test_joint_start_keeps_neural_scope_and_close_restores_outer_spacing(monkeypatch):
    adapter = fixture()
    calls = []
    original_place = lambda scene, clearance=0: None
    control = SimpleNamespace(
        explicit_packet_adapter=adapter, _place_pose=original_place,
        geometry=SimpleNamespace(target_bin_half_size_m=[0.063, 0.035], bin_wall_thickness_m=0.006),
        half_size=[0.025, 0.0031666667, 0.0125],
    )
    neural = object()

    def parent_start(self, observation):
        self.variable_branch = True
        self.inner = SimpleNamespace(controller=control)
        self.variable_payload = neural

    def parent_close(self):
        assert control._place_pose is original_place
        assert self.variable_payload is neural
        calls.append("parent_close")

    monkeypatch.setattr(VariablePayloadDiagnostic, "start", parent_start)
    monkeypatch.setattr(VariablePayloadDiagnostic, "close", parent_close)
    policy = JointPayloadSpacingDiagnostic.__new__(JointPayloadSpacingDiagnostic)
    policy.emit_neural = lambda event: None
    policy.start({})
    assert policy.variable_payload is neural
    assert control._place_pose == policy.joint_spacing.wrapper
    policy.close()
    assert calls == ["parent_close"]


def test_joint_does_not_change_inactive_branch(monkeypatch):
    def start(self, observation):
        self.variable_branch = False

    monkeypatch.setattr(VariablePayloadDiagnostic, "start", start)
    policy = JointPayloadSpacingDiagnostic.__new__(JointPayloadSpacingDiagnostic)
    policy.emit_neural = lambda event: None
    policy.start({})
    assert policy.joint_spacing is None
