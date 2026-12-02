"""Keep a brief upright belief while public geometry is stable and contact-free."""

import math

from neural_upright_confirmation import confirms_upright


class UprightMemory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.key = None
        self.step = None
        self.center = None
        self.last_reason = 'no confirmation'

    def accepts(self, score, cutoff, count, key, step, center, pad_force):
        self.last_check = {
            'key': list(key), 'previous_key': None if self.key is None else list(self.key),
            'age_steps': None if self.step is None else step - self.step,
            'center_delta_m': None if center is None or self.center is None else math.dist(center, self.center),
            'pad_force': float(pad_force),
        }
        if pad_force >= .15:
            self.clear()
            self.last_reason = 'contact'
            return False
        if confirms_upright(score, cutoff, count):
            self.key, self.step, self.center = key, step, tuple(center)
            self.last_reason = 'fresh strict CNN confirmation'
            return True
        objects = score.get('objects', [])
        supported = (
            self.key == key and self.step is not None and 0 <= step - self.step <= 12
            and score.get('state') == 'measured' and len(objects) == count and count > 0
            and center is not None and math.dist(center, self.center) <= .004
            and all(row['in_frame_fraction'] >= .8
                    and row['visible_pixels'] >= max(6, .8 * row['projected_pixels'])
                    and row['visible_upright_mean'] is not None
                    and row['visible_upright_mean'] >= .8
                    and row['visible_tilted_mean'] is not None
                    and row['visible_tilted_mean'] <= .1 for row in objects)
        )
        if supported:
            self.last_reason = 'recent strict confirmation with stable public geometry'
            return True
        self.clear()
        self.last_reason = 'confirmation expired or public evidence changed'
        return False
