"""Seal a live action prefix and export synchronized offline geometry without rerendering."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from audit_target_motion_replay import ReplayAudit


class GeometryReplay(ReplayAudit):
    def __init__(self,env,actions):
        super().__init__(env,actions)
        self.samples=[]
        self.max_force_error=0.

    def act(self,observation,task=''):
        step=len(self.rows)
        expected=self.actions[step]
        error=float(np.max(np.abs(np.asarray(expected['force_public'])-observation['observation.force'])))
        self.max_force_error=max(self.max_force_error,error)
        if error>2e-4:raise ValueError(f'Force replay divergence at {step}: {error}')
        action=super().act(observation,task)
        if step%1==0:
            env=self.environment;bodies=np.asarray(env._cookie_bodies)
            xyz=env.data.xpos[bodies].copy();rot=env.data.xmat[bodies].reshape(-1,3,3).copy()
            source_count=sum(env.privileged_cookie_in_source(i) for i in range(len(bodies)))
            target_count=sum(env.privileged_cookie_in_target(i) for i in range(len(bodies)))
            source_top=(env.data.xpos[env._source_bin_body,2]+env.config.cookie_transfer.source_wall_base_z_m
                        +env.config.cookie_transfer.source_bin_wall_height_m)
            lifted=np.flatnonzero((xyz[:,2]>source_top+.007)&(np.linalg.norm(xyz-np.asarray(observation['observation.eef_pose'][:3]),axis=1)<.11))
            self.samples.append({'step':step,'phase':expected.get('executed_phase'),
                'source_count':int(source_count),'target_count':int(target_count),'high_center_near_wrist_ids':lifted.tolist(),
                'cookie_xyz':xyz.astype(np.float32),'cookie_rotation':rot.astype(np.float32),
                'source_xyz':env.data.xpos[env._source_bin_body].astype(np.float32),
                'target_xyz':env.data.xpos[env._target_bin_body].astype(np.float32),
                'target_rotation':env.data.xmat[env._target_bin_body].reshape(3,3).astype(np.float32),
                'public_eef':np.asarray(observation['observation.eef_pose']).copy(),
                'public_force':np.asarray(observation['observation.force']).copy(),
                'public_state':np.asarray(observation['observation.state']).copy()})
        return action


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=1200)
    args=parser.parse_args();args.output.mkdir(exist_ok=False)
    lines=[]
    with (args.source/'frames/executed-actions.jsonl').open() as stream:
        for _ in range(args.steps):
            line=stream.readline()
            if not line.endswith('\n'):raise ValueError('Requested prefix is not fully committed yet')
            json.loads(line);lines.append(line)
    prefix=''.join(lines);(args.output/'sealed-actions.jsonl').write_text(prefix)
    case=json.loads((args.source/'case.json').read_text());actions=list(map(json.loads,lines))
    benchmark=make_cookie_benchmark(case['task'],profile=case['profile'],protocol='course-v1',max_steps=len(actions))
    env=benchmark.create_env(render_cameras=False);replay=GeometryReplay(env,actions)
    try:benchmark.run_episode(replay,case['seed'],env=env)
    finally:env.close()
    arrays={key:np.stack([row[key] for row in replay.samples]) for key in [
        'cookie_xyz','cookie_rotation','source_xyz','target_xyz','target_rotation','public_eef','public_force','public_state']}
    arrays['steps']=np.asarray([row['step'] for row in replay.samples])
    np.savez_compressed(args.output/'world-geometry.npz',**arrays)
    timeline=[{key:row[key] for key in ['step','phase','source_count','target_count','high_center_near_wrist_ids']} for row in replay.samples]
    result={'scope':'Offline GT diagnosis/labels only; no actor input, no independent pass sample',
        'source':str(args.source),'sealed_prefix_sha256':hashlib.sha256(prefix.encode()).hexdigest(),
        'steps':len(replay.rows),'max_wrist_error':max(row['wrist_prefix_error'] for row in replay.rows),
        'max_force_error':replay.max_force_error,'samples':len(replay.samples),
        'max_target_count':max(row['target_count'] for row in timeline),'timeline':timeline,
        'images':'Reference source frames at original saved timestamps; no image copies'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='timeline'}))


if __name__=='__main__':main()
