"""Use the initial target's nominal camera frame without changing legacy source fits."""

from rim_transport_refresh import RimTransportRefresh


class NominalCameraTracker:
    def __init__(self, template):
        self.template = template
        self.camera = None

    def read(self, image, legacy_camera):
        if self.camera is None:
            raise ValueError("Current public nominal camera is required")
        proposal, reason = self.template.read(image, self.camera)
        if proposal is not None:
            proposal = {**proposal, "projection_frame": "nominal robot camera used by initial target"}
        return proposal, reason


class ConsistentRimRefresh(RimTransportRefresh):
    def __init__(self, vision, control, tracker, camera_for_observation, emit):
        self.camera_for_observation = camera_for_observation
        self.camera_tracker = NominalCameraTracker(tracker)
        super().__init__(vision, control, self.camera_tracker, emit)

    def fit(self, observation, cameras):
        if self.control.stage in {"TRANSPORT", "PREPLACE_OBSERVE"}:
            self.camera_tracker.camera = self.camera_for_observation(observation)
        # The original fit still receives its original source-calibrated cameras.
        return super().fit(observation, cameras)
