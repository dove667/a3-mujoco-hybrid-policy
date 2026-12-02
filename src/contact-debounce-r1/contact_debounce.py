"""Track two consecutive public unilateral contact samples."""


class ContactPersistence:
    def __init__(self):
        self.pending_key = None
        self.pending_step = None

    def update(self, key, step, previous_force, pads, eligible):
        moderate = 6.5 <= max(pads) <= 12 and min(pads) < 0.25
        if not eligible or not moderate:
            self.pending_key = self.pending_step = None
            return "unchanged"
        confirmed = self.pending_key == key and step == self.pending_step + 1
        self.pending_key = self.pending_step = None
        if confirmed:
            return "confirm"
        if previous_force < 3:
            self.pending_key, self.pending_step = key, step
            return "defer"
        return "unchanged"
