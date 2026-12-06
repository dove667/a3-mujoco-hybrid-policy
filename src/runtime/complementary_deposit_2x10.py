"""Place the second five-cookie load in the remaining rows of the same column."""

import numpy as np

from geometry_deposit_2x10 import FirstDepositServo


class ComplementaryDepositServo(FirstDepositServo):
    def __init__(self, env, target_pose, observation):
        super().__init__(env, target_pose, 5, observation)
        slots = np.asarray(env.config.cookie_transfer.target_slots_local_m)
        column_x = np.unique(slots[:, 0])[self.target_column]
        rows = slots[np.isclose(slots[:, 0], column_x), 1]
        if len(rows) != 10:
            raise ValueError("Complementary placement expects ten rows in the chosen column")
        row_spacing = rows[5:].mean() - rows[:5].mean()
        yaw = target_pose[2]
        shift = (row_spacing + 0.008) * np.array([-np.sin(yaw), np.cos(yaw), 0])
        self.place += shift
        self.above += shift
        self.retreat += shift
