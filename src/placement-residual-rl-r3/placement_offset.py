"""Apply a fixed per-batch residual after the frozen public placement planner."""

import numpy as np

from placement_actor import ACTION_OFFSETS_M


def target_belief(control, scene):
    return getattr(control, "_target_box_reference", None) or scene.get("target_box")


def public_features(control, scene):
    """Use public robot measurements and existing RGB-derived geometric beliefs."""
    observation = control._obs
    box = target_belief(control, scene)
    if not isinstance(box, dict):
        return None
    held_center = getattr(control, "_held_center_local", None)
    held_rotation = getattr(control, "_held_cookie_local", None)
    if held_center is None or held_rotation is None:
        return None
    force = np.asarray(observation["observation.force"], dtype=float)
    eef = np.asarray(observation["observation.eef_pose"], dtype=float)
    state = np.asarray(observation["observation.state"], dtype=float)
    if len(force) < 14 or len(eef) < 7 or len(state) < 8:
        return None
    yaw = float(box.get("yaw", 0.))
    center = np.asarray(box["center"], dtype=float)
    held_center = np.asarray(held_center, dtype=float)
    held_rotation = np.asarray(held_rotation, dtype=float)
    if center.shape != (3,) or held_center.shape != (3,) or held_rotation.shape != (3, 3):
        return None
    values = np.r_[
        1., control.batch_index / 3., control.count / 5.,
        float(box.get("confidence", 0.) or 0.), np.sin(yaw), np.cos(yaw),
        (eef[:3] - center) / .1, held_center / .05, force[12:14] / 10.,
        state[7], held_rotation[:, 2], control.total_steps / 3200.,
        control._target_force / 5.,
    ]
    if values.shape != (20,) or not np.isfinite(values).all():
        return None
    return np.clip(values, -5, 5).astype(np.float32)


class PlacementOffsetHook:
    """Preserve the exact parent return for action0, unverified grasps and repairs."""

    def __init__(self, control, choose, emit):
        self.control = control
        self.choose = choose
        self.emit = emit
        self.decisions = {}
        self.original = control._place_pose
        control._place_pose = self.place_pose

    def restore(self):
        self.control._place_pose = self.original

    def place_pose(self, scene, clearance=0.):
        position, rotation = self.original(scene, clearance)
        control = self.control
        if (control._repairing
                or not (control.current_report or {}).get("grasp_verified", False)):
            return position, rotation
        batch = control.batch_index
        if batch not in self.decisions:
            features = public_features(control, scene)
            if features is None:
                return position, rotation
            decision = dict(self.choose(features))
            action = decision["action"]
            if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
                    or not 0 <= action < len(ACTION_OFFSETS_M)):
                raise ValueError("Placement action must be an integer in0..4")
            decision.update(action=int(action), event="placement_residual_decision",
                            batch=batch, controller_step=control.total_steps,
                            public_features=features.tolist())
            self.decisions[batch] = decision
            # The outer trace reserves "action" for fourteen-dimensional motor actions.
            event = {name: value for name, value in decision.items() if name != "action"}
            event["residual_action"] = int(action)
            self.emit(event)
        local_xy = np.asarray(ACTION_OFFSETS_M[self.decisions[batch]["action"]])
        if not np.any(local_xy):
            return position, rotation
        yaw = float(target_belief(control, scene).get("yaw", 0.))
        c, s = np.cos(yaw), np.sin(yaw)
        world_delta = np.r_[np.array([[c, -s], [s, c]]) @ local_xy, 0.]
        control._expected_local_center[:2] += local_xy
        return np.asarray(position, dtype=float) + world_delta, rotation
