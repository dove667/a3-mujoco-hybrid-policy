"""Offline current target labels; never imported by an acting policy."""

import numpy as np
from a3_dual_arm_sim.tasks.cookie_scenarios import A3CookieScenarioEnv


def offline_progress_labels(env):
    bodies = [env._target_bin_body]
    if getattr(env, "_spare_body", None) is not None:
        bodies.append(env._spare_body)
    bodies.sort(key=lambda body: (-env.data.xpos[body, 1], env.data.xpos[body, 0]))
    active = (
        [int(i) for i in np.flatnonzero(env._active)]
        if hasattr(env, "_active")
        else list(range(env.task_config.cookie_count))
    )
    original = env._target_bin_body
    targets = []
    try:
        for body in bodies:
            env._target_bin_body = body
            valid = sum(env._cookie_inside_target(i) for i in active)
            contained, upright = 0, 0
            rotation = env.data.xmat[body].reshape(3, 3)
            cosine = np.cos(env.task_config.max_tilt_rad)
            for index in active:
                if not A3CookieScenarioEnv._inside_bin_region(env, index, body):
                    continue
                contained += 1
                cookie = env.data.xmat[env._cookie_bodies[index]].reshape(3, 3)
                relative = rotation.T @ cookie
                upright += int(
                    abs(relative[2, 2]) >= cosine or abs(cookie[2, 2]) >= cosine
                )
            targets.append(
                {
                    "center_xy_m": env.data.xpos[body, :2].tolist(),
                    "yaw_cos_sin": [float(rotation[0, 0]), float(rotation[1, 0])],
                    "physical_capacity": len(
                        env.config.cookie_transfer.target_slots_local_m
                    ),
                    "valid_count": int(valid),
                    "contained_count": contained,
                    "upright_contained_count": upright,
                }
            )
    finally:
        env._target_bin_body = original
    return {"instance_count": len(targets), "targets": targets}
