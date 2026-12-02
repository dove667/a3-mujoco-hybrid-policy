"""Add offline tilt/contact labels without changing the policy observation or reward."""
import numpy as np
import mujoco

from process_recorder import ProcessRecorder


class QualityProcessRecorder(ProcessRecorder):
    def after_step(self, result, env):
        bodies = tuple(env._cookie_bodies)
        body_to_cookie = {int(body): i for i, body in enumerate(bodies)}
        vertical = np.asarray(env.data.xmat[list(bodies)])[:, 8]
        tilt = np.degrees(np.arccos(np.clip(np.abs(vertical), 0., 1.)))
        walls = set()
        for contact in env.data.contact[:env.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            body_a, body_b = int(env.model.geom_bodyid[a]), int(env.model.geom_bodyid[b])
            if body_a == env._target_bin_body and body_b in body_to_cookie:
                wall_geom, cookie = a, body_to_cookie[body_b]
            elif body_b == env._target_bin_body and body_a in body_to_cookie:
                wall_geom, cookie = b, body_to_cookie[body_a]
            else:
                continue
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, wall_geom) or ''
            if 'wall' in name:
                walls.add(cookie)
        self.offline_quality = {
            'cookie_tilt_deg': np.round(tilt, 2).tolist(),
            'target_wall_contact_cookie_ids': sorted(walls),
        }
        return super().after_step(result, env)

    def write(self, record):
        if record['event'] == 'step':
            record = {**record, 'quality_offline_after_step': self.offline_quality}
        return super().write(record)
