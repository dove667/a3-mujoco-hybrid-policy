"""Provide the standard RGB readings when a hybrid policy actually requests them."""

CAMERA_PREFIX = "observation.images."


class CameraObservation(dict):
    def __init__(self, observation, env):
        super().__init__(observation)
        self.env = env
        self.rendered = set()

    def __getitem__(self, key):
        if key in self and key.startswith(CAMERA_PREFIX) and key not in self.rendered:
            previous = self.env.render_cameras
            self.env.render_cameras = True
            try:
                self[key] = self.env._render_camera(key.removeprefix(CAMERA_PREFIX))
            finally:
                self.env.render_cameras = previous
            self.rendered.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


class OnDemandCameraPolicy:
    def __init__(self, policy, env):
        self.policy = policy
        self.env = env
        self.rendered_frames = 0

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def act(self, observation, task=""):
        current = CameraObservation(observation, self.env)
        action = self.policy.act(current, task)
        self.rendered_frames += len(current.rendered)
        return action
