"""Use RGB occupancy only when the existing source plan is missing or contradicted."""

import os
from anchor_planning_policy import SameColumnAnchorDiagnostic, build_policy
from evaluate_planned_source_windows import PlannedSourceWindows
from occupancy_runtime import SourceOccupancyReader
from occupancy_windows import select_disjoint_windows
from precontact_target_policy import VisionEstimator as LargeVision, fit_boxes_with_precontact_prior
from public_controller_readout import policy_controller
from source_packet_plan import install_source_packets, requires_source_replan

ORIGINAL_SELECT_GROUPS = PlannedSourceWindows.select_groups


def select_groups_with_rgb_fallback(self):
    ORIGINAL_SELECT_GROUPS(self)
    probability = getattr(self, 'initial_rgb_occupancy', None)
    if len(self.plan) == 2 or probability is None:
        return
    proposed = select_disjoint_windows(probability, 2, .95)
    if not proposed:
        return
    self.plan = [{**row, 'state':'present', 'count_interval':[5,5], 'views':[],
                  'evidence_basis':'joint front/left-wrist RGB occupancy model'} for row in proposed]
    self.occupancy_plan_emit({'event':'initial_rgb_small_source_fallback', 'groups':self.plan,
                             'scope':'joint model evidence; independent camera votes are not fabricated'})


class OccupancyPlanningDiagnostic(SameColumnAnchorDiagnostic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.occupancy_reader = SourceOccupancyReader(os.environ['A3_SOURCE_OCCUPANCY_WEIGHTS'])

    def start(self, observation):
        super().start(observation)
        probability = self.occupancy_reader.read(observation)
        capacity = self.events[0]['capacity']
        self.events.append({'event':'initial_rgb_source_occupancy',
                            'probability':probability.tolist(), 'threshold':.95})
        active = getattr(self.inner, 'active', None)
        if capacity == 10 and isinstance(active, PlannedSourceWindows):
            active.initial_rgb_occupancy = probability.copy()
            active.occupancy_plan_emit = self.events.append
        elif capacity == 20:
            control = policy_controller(self)
            groups = select_disjoint_windows(probability, 4, .95)
            installed = (control is not None and bool(groups)
                         and requires_source_replan(control, probability)
                         and install_source_packets(control, groups, self.events.append))
            self.events.append({'event':'initial_rgb_large_source_replan', 'installed':bool(installed),
                                'proposed_groups':groups})


def make_candidate():
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    PlannedSourceWindows.select_groups = select_groups_with_rgb_fallback
    return build_policy(OccupancyPlanningDiagnostic)


def make_baseline():
    LargeVision._fit_boxes = fit_boxes_with_precontact_prior
    PlannedSourceWindows.select_groups = ORIGINAL_SELECT_GROUPS
    return build_policy(SameColumnAnchorDiagnostic)
