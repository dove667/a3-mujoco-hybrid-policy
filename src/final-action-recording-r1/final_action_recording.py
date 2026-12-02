"""Capture the final returned action after every policy overlay has run."""

import json
import numpy as np


def install_final_action_recording(policy):
    if getattr(policy, '_final_action_recording_installed', False):
        raise ValueError('Final action recording is already installed')
    original = policy.act

    def act(observation, task=''):
        path = policy.frames / 'executed-actions.jsonl'
        offset = path.stat().st_size if path.exists() else 0
        before = len(policy.executed_actions)
        if before == 0 and offset:
            raise ValueError('Preserve prior episode actions; use a new artifact directory')
        action = original(observation, task)
        if len(policy.executed_actions) != before + 1:
            raise ValueError('Require exactly one inner action record per returned action')
        inner = policy.executed_actions[-1]
        final = np.asarray(action)
        previous = np.asarray(inner['action'])
        if previous.shape != final.shape:
            raise ValueError('Inner and final action schemas differ')
        changed = np.flatnonzero(previous != final).tolist()
        row = {**inner, 'action':final.tolist(), 'action_source':'final_outer_policy_return',
               'final_action_correction_fields':changed}
        if changed:
            row['pre_final_outer_action'] = inner['action']
        with path.open('r+b') as stream:
            stream.seek(offset)
            tail = stream.read()
            if len(tail.splitlines()) != 1 or json.loads(tail)['action'] != inner['action']:
                raise ValueError('Inner action writer changed; preserve the file for inspection')
            stream.seek(offset)
            stream.write((json.dumps(row)+'\n').encode())
            stream.truncate()
        policy.executed_actions[-1] = row
        return action

    policy.act = act
    policy._final_action_recording_installed = True
    return policy
