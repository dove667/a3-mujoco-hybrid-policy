"""Retain R1 actions and preserve post-reset events plus final returned-action records."""

from final_action_recording import install_final_action_recording
from release_opening_policy import make_candidate as make_release_candidate
from release_opening_guard import ReleaseOpeningGuard
from anchor_planning_policy import make_same_column_anchor
from public_controller_readout import policy_controller


def make_candidate():
    policy=make_release_candidate()
    original_reset=policy.reset

    def emit(event):
        control=policy_controller(policy)
        policy.events.append({**event, 'returned_action_index':len(policy.executed_actions)-1,
                              'controller_step':None if control is None else control.total_steps})

    def reset(context):
        original_reset(context)
        policy.release_opening_guard=ReleaseOpeningGuard(emit)

    policy.reset=reset
    return install_final_action_recording(policy)


def make_baseline():
    return install_final_action_recording(make_same_column_anchor())
