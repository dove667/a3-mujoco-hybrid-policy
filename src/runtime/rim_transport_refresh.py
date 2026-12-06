"""Apply supported current rim poses before the existing frozen PLACE goal."""

import copy

from public_target_pose import apply_target_pose


class RimTransportRefresh:
    def __init__(self, vision, control, tracker, emit):
        self.vision, self.control, self.tracker, self.emit = vision, control, tracker, emit
        self.original_fit = vision._fit_boxes
        self.batch = None
        self.pose = None
        self.accepted_step = None
        self.last_read_step = None
        self.installed = True

        def fit(observation, cameras):
            return self.fit(observation, cameras)

        self.wrapper = fit
        vision._fit_boxes = fit

    def fit(self, observation, cameras):
        boxes = self.original_fit(observation, cameras)
        control = self.control
        if self.batch != control.batch_index:
            self.batch = control.batch_index
            self.pose, self.accepted_step, self.last_read_step = None, None, None
        if control.stage not in {"TRANSPORT", "PREPLACE_OBSERVE"}:
            return boxes
        step = control.total_steps
        if self.last_read_step != step:
            self.last_read_step = step
            proposal, reason = self.tracker.read(
                observation["observation.images.front"], cameras["front"])
            if proposal is not None:
                self.pose, self.accepted_step = proposal, step
            self.emit({
                "event": "read_public_rigid_rim", "controller_motor": step,
                "batch": self.batch, "accepted": proposal is not None,
                "reason": reason, "proposal": proposal,
                "cached_age_steps": step - self.accepted_step if self.pose is not None else None,
            })
        if self.pose is None or step - self.accepted_step > 30:
            return boxes
        updated = apply_target_pose(boxes, self.pose)
        target = updated["target_box"]
        target["position_source"] = "current public rigid-rim template"
        if self.accepted_step == step:
            target.update(visible=True, occluded=False, anchor_confirmed=True,
                          visible_rim_fraction=self.pose["rim_area_fraction"])
        self.vision.v6_target_anchor = copy.deepcopy(target)
        self.emit({
            "event": "apply_public_rigid_rim", "controller_motor": step,
            "batch": self.batch, "cached_age_steps": step - self.accepted_step,
            "proposal": self.pose,
        })
        return updated

    def restore(self):
        if not self.installed:
            return
        if self.vision._fit_boxes is not self.wrapper:
            raise ValueError("Another component replaced the rim-refresh hook")
        self.vision._fit_boxes = self.original_fit
        self.installed = False
