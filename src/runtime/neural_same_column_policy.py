"""Test wrist-confirmed upright refits for the same-column source fallback."""

import json
import os

import course_runtime
import evaluate_planned_source_windows
from upright_memory import UprightMemory
from public_controller_readout import policy_controller
from public_source_upright import PublicSourceUpright
from source_window_fallback import choose_windows
from rank_two_view_source_windows import two_views_agree

PHASES = {'SELECT', 'SOURCE_OBSERVE', 'APPROACH', 'ALIGN_APPROACH',
          'LOCAL_ALIGN', 'XY_COARSE', 'ALIGN_OBSERVE', 'ALIGN_RETURN'}


class NeuralSameColumnPolicy(course_runtime.DiagnosticBaseline):
    def reset(self, context):
        super().reset(context)
        self.neural_control = None
        self.upright_reader = None
        self.fit_checks = 0
        self.upright_memory = UprightMemory()

    def act(self, observation, task=''):
        prior = policy_controller(self) if self.started else None
        if prior is not None and (prior.stage not in PHASES or max(prior._touch(observation)) >= .15):
            self.upright_memory.clear()
        action = super().act(observation, task)
        active = getattr(self.inner, 'active', None)
        plan = getattr(active, 'plan', [])
        if len(plan) != 2 or plan[0]['column'] != plan[1]['column']:
            return action
        control = policy_controller(self)
        if control is None or control is self.neural_control:
            return action
        self.upright_reader = PublicSourceUpright(os.environ['A3_SOURCE_DENSE_WEIGHTS'])
        actor = getattr(self.inner, 'policy', None) or self.inner.active
        actor = getattr(actor, 'transfer', actor)
        vision = actor.vision
        source_views = getattr(active.view, 'modified_views', {})
        reference_supported = any(
            row['column'] == 1 and two_views_agree(row)
            for view in source_views.values() for row in view['readings']
        )
        if not reference_supported:
            def fit_without_unconfirmed_reference(*args, **kwargs):
                return vision._inner_base_fit_selected_group(*args, **kwargs)
            vision._fit_selected_group = fit_without_unconfirmed_reference
            event = {'event': 'skip_unconfirmed_source1_reference',
                     'basis': 'no complete source1 group confirmed in both public views',
                     'selected_column': plan[0]['column']}
            self.events.append(event)
            print(json.dumps(event), flush=True)
        native_fit = vision._inner_base_fit_selected_group

        def fit(obs, cameras, centers, indices, source_error, allow_tilt=True):
            result = native_fit(obs, cameras, centers, indices, source_error, allow_tilt)
            if (result is None or control.stage not in PHASES or not allow_tilt
                    or not result.get('tilt_verified') or result['tilt_deg'] <= 10
                    or max(control._touch(obs)) >= .15):
                return result
            upright = native_fit(obs, cameras, centers, indices, source_error, False)
            score = self.upright_reader.score_fit(vision, obs, cameras['left_wrist'], upright)
            accepted = self.upright_memory.accepts(
                score, self.upright_reader.cutoff, control.count, tuple(indices),
                control.total_steps, upright['center'][:2] if upright else None,
                max(control._touch(obs)),
            )
            if accepted or self.fit_checks < 4:
                event = {'event': 'same_column_neural_fit_check', 'step': control.total_steps,
                         'batch': control.batch_index, 'phase': control.stage,
                         'native_tilt_deg': float(result['tilt_deg']), 'accepted': accepted,
                         'cutoff': self.upright_reader.cutoff, 'public_roi_score': score,
                         'memory_reason': self.upright_memory.last_reason,
                         'upright_center': None if upright is None else upright['center'].tolist(),
                         'memory_check': self.upright_memory.last_check}
                self.events.append(event)
                print(json.dumps(event, default=course_runtime.json_default), flush=True)
            self.fit_checks += 1
            if not accepted:
                return result
            return {**upright, 'orientation_source': 'frozen wrist CNN with complete public CAD regions'}

        vision._inner_base_fit_selected_group = fit
        self.neural_control = control
        return action


def make_candidate():
    evaluate_planned_source_windows.choose_windows = choose_windows
    course_runtime.DiagnosticBaseline = NeuralSameColumnPolicy
    return course_runtime.make_baseline()
