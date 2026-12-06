"""Limit carrying translation increments using the controller's own stage."""


class TransportStepCap:
    def __init__(self, control, emit, *, enabled):
        self.control = control
        self.original = control._servo
        self.enabled = enabled
        self.changed_calls = 0
        self.reported_batches = set()

        def servo(observation, target, rotation, speed=0.004, *args, **kwargs):
            capped = (
                min(speed, 0.0075)
                if self.enabled and control.stage == "TRANSPORT"
                else speed
            )
            if capped != speed:
                self.changed_calls += 1
                batch = control.batch_index
                if batch not in self.reported_batches:
                    self.reported_batches.add(batch)
                    emit(
                        {
                            "event": "apply_public_transport_step_cap",
                            "batch": batch,
                            "original_translation_step_m": speed,
                            "capped_translation_step_m": capped,
                        }
                    )
            return self.original(observation, target, rotation, capped, *args, **kwargs)

        control._servo = servo

    def restore(self):
        self.control._servo = self.original
