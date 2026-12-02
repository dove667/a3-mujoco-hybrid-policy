"""Add a bounded closure margin only while carrying a verified five-object grasp."""

import numpy as np


class LoadedGripMargin:
    def __init__(self, control, bias, emit):
        if not np.isfinite(bias) or not 0 <= bias <= 0.01:
            raise ValueError("Require a finite closure margin between0 and0.01")
        self.control, self.bias, self.emit = control, float(bias), emit
        self.original = control._servo
        self.seen = set()
        control._servo = self.servo

    def restore(self):
        self.control._servo = self.original

    def servo(self, observation, *args, **kwargs):
        action, reached = self.original(observation, *args, **kwargs)
        control = self.control
        report = control.current_report or {}
        pads = np.asarray(observation["observation.force"])[12:14]
        if (
            control.stage not in {"LIFT", "TRANSPORT", "PLACE"}
            or control.count != 5
            or report.get("grasp_verified") is not True
            or getattr(control, "_carrying_recovery", False)
            or len(pads) != 2
            or not np.isfinite(pads).all()
            or min(pads) < 0.25
            or max(pads) > 2.2
        ):
            return action, reached
        value = np.asarray(action)
        if value.shape != (14,) or not np.isfinite(value[6]):
            return action, reached
        previous = (float(value[6]) + 1) / 2
        target = max(0.0, previous - self.bias)
        key = control.batch_index, control.ledger.get("attempts", 0)
        if key not in self.seen:
            self.seen.add(key)
            self.emit(
                {
                    "event": "loaded_grip_margin_exposure",
                    "controller_step": control.total_steps,
                    "batch": control.batch_index,
                    "attempt": key[1],
                    "stage": control.stage,
                    "closure_margin": self.bias,
                    "public_pads_n": pads.tolist(),
                    "original_target_opening": previous,
                    "target_opening": target,
                    "input_contract": "Verified public grasp report and fingertip force; fixed actuator hyperparameter",
                }
            )
        if self.bias == 0:
            return action, reached
        adjusted = value.copy()
        adjusted[6] = 2 * target - 1
        return adjusted, reached
