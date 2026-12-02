"""Replay public actions and label finger contacts offline for failure diagnosis."""

import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from collect_dense_geometry import GeometryReplay


class ContactReplay(GeometryReplay):
    def __init__(self, env, actions):
        super().__init__(env, actions)
        self.contact_rows = []

    def act(self, observation, task=""):
        step = len(self.rows)
        action = super().act(observation, task)
        if step < 600:
            return action
        env = self.environment
        contacts = []
        for index in range(env.data.ncon):
            contact = env.data.contact[index]
            names, bodies = [], []
            for geom in [contact.geom1, contact.geom2]:
                names.append(mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,int(geom)) or str(geom))
                body = int(env.model.geom_bodyid[geom])
                bodies.append(mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_BODY,body) or str(body))
            if not any("finger" in value.lower() for value in names+bodies):
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(env.model, env.data, index, wrench)
            if abs(wrench[0]) < .02:
                continue
            contacts.append({
                "geoms": names, "bodies": bodies, "normal_force_n": float(wrench[0]),
                "world_position": np.asarray(contact.pos).tolist(),
            })
        self.contact_rows.append({
            "step": step, "phase": self.actions[step]["executed_phase"],
            "public_pads_n": np.asarray(observation["observation.force"])[12:14].tolist(),
            "public_opening": float(observation["observation.state"][7]),
            "contacts_offline": contacts,
        })
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--steps",type=int,default=720)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    lines = (args.source/"frames/executed-actions.jsonl").read_text().splitlines(keepends=True)[:args.steps]
    if len(lines) != args.steps:
        raise ValueError("Requested sealed prefix unavailable")
    actions = [json.loads(line) for line in lines]
    case = json.loads((args.source/"case.json").read_text())
    benchmark = make_cookie_benchmark(case["task"],profile=case["profile"],protocol="course-v1",max_steps=len(actions))
    env = benchmark.create_env(render_cameras=False)
    replay = ContactReplay(env, actions)
    try:
        benchmark.run_episode(replay,case["seed"],env=env)
    finally:
        env.close()
    arrays = {key:np.stack([row[key] for row in replay.samples]) for key in [
        "cookie_xyz","cookie_rotation","source_xyz","target_xyz","target_rotation",
        "public_eef","public_force","public_state"]}
    np.savez_compressed(args.output/"world-geometry.npz",**arrays)
    (args.output/"contacts-offline.json").write_text(json.dumps(replay.contact_rows,indent=2)+"\n")
    timeline = [{key:row[key] for key in [
        "step","phase","source_count","target_count","high_center_near_wrist_ids"
    ]} for row in replay.samples]
    summary = {
        "scope":"Offline labels/diagnosis only;no actor contact graph or native pass sample",
        "source":str(args.source.resolve()),"steps":len(replay.rows),
        "sealed_prefix_sha256":hashlib.sha256("".join(lines).encode()).hexdigest(),
        "max_wrist_error":max(row["wrist_prefix_error"] for row in replay.rows),
        "max_force_error":replay.max_force_error,"timeline":timeline,
    }
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:value for key,value in summary.items() if key!="timeline"}))


if __name__ == "__main__":
    main()
