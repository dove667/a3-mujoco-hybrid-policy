"""Keep the public near-field alignment pose above premature source contact."""

import numpy as np

ALIGNMENT_STAGES = frozenset({"ALIGN_APPROACH", "LOCAL_ALIGN", "ALIGN_RETURN"})


class HighPreinsertScope:
    """Raise alignment waypoints while leaving the eventual insertion pose intact."""

    def __init__(self, control, emit, *, clearance):
        clearance = float(clearance)
        if not np.isfinite(clearance) or not 0 <= clearance <= 0.02:
            raise ValueError("Require finite additional clearance in[0,.02]m")
        self.control, self.emit, self.clearance = control, emit, clearance
        self.original_servo = control._servo
        self.wrapper = self.servo
        self.seen_batches = set()
        self.installed = True
        control._servo = self.wrapper

    def servo(self, observation, target, rotation, speed=0.004, tolerance=0.0025):
        control = self.control
        preinsert = getattr(control, "_preinsert", None)
        applies = (
            self.clearance > 0
            and control.stage in ALIGNMENT_STAGES
            and preinsert is not None
            and np.array_equal(np.asarray(target), np.asarray(preinsert))
        )
        effective = target
        if applies:
            effective = np.asarray(target, dtype=float).copy()
            effective[2] += self.clearance
            if control.batch_index not in self.seen_batches:
                self.seen_batches.add(control.batch_index)
                self.emit({
                    "event": "raise_public_preinsert_observation",
                    "motor": control.total_steps, "batch": control.batch_index,
                    "clearance_m": self.clearance,
                    "base_target": np.asarray(target).tolist(),
                    "effective_target": effective.tolist(),
                    "scope": "Alignment only; grasp/descent target and verification unchanged",
                })
        return self.original_servo(observation, effective, rotation, speed, tolerance)

    def restore(self):
        if not self.installed:
            return
        if self.control._servo is not self.wrapper:
            raise ValueError("Another component replaced the preinsert servo hook")
        self.control._servo = self.original_servo
        self.installed = False
