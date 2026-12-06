"""Select from the public task and source column; official scoring is external."""
import re
from controllers.two5_source1.policy import make_policy_b as make_two5_source1
from controllers.two5_inner.policy import make_policy_b as make_two5_inner
from controllers.two5_outer.policy import make_policy_b as make_two5_outer
from controllers.two10_source1.policy import make_policy_b as make_two10_source1
from controllers.two10_inner.policy import make_policy_b as make_two10_inner
from controllers.two10_outer.policy import make_policy_b as make_two10_outer

class VisualForcePolicy:
    action_mode = 'cartesian_delta'
    name = 'v10_visual_force_rules'

    def __init__(self):
        self.makers = {'two5_source1': make_two5_source1, 'two5_inner': make_two5_inner, 'two5_outer': make_two5_outer, 'two10_source1': make_two10_source1, 'two10_inner': make_two10_inner, 'two10_outer': make_two10_outer}
        self.parents = {}
        self.active = None

    def reset(self, context):
        task = 'two10' if '20 cookies' in str(context.task).lower() else 'two5'
        match = re.search(r'source column\s+(\d+)', str(context.task), re.I)
        self.selected_source_column = int(match.group(1)) if match else 1
        branch = 'source1' if self.selected_source_column == 1 else 'inner' if self.selected_source_column in (2, 3) else 'outer'
        self.selected_parent = task + '_' + branch
        if self.selected_parent not in self.parents:
            self.parents[self.selected_parent] = self.makers[self.selected_parent]()
        self.active = self.parents[self.selected_parent]
        self.active.reset(context)

    def act(self, observation, task=''):
        if self.active is None:
            raise RuntimeError('reset before act')
        return self.active.act(observation, task)

    def __getattr__(self, name):
        active = self.__dict__.get('active')
        if active is None:
            raise AttributeError(name)
        return getattr(active, name)

    @property
    def finished(self):
        return False if self.active is None else self.active.finished

    @property
    def phase_name(self):
        return 'UNINITIALIZED' if self.active is None else self.active.phase_name

    def close(self):
        for parent in self.parents.values():
            parent.close()

def make_policy_b():
    return VisualForcePolicy()

def make_policy():
    return VisualForcePolicy()

RUNTIME_DEPENDENCIES = ['policy.py', 'controllers/__init__.py', 'controllers/two10_inner/__init__.py', 'controllers/two10_inner/perception.py', 'controllers/two10_inner/placement_audit.py', 'controllers/two10_inner/policy.py', 'controllers/two10_inner/rule_controller.py', 'controllers/two10_outer/__init__.py', 'controllers/two10_outer/b2_supervisor.py', 'controllers/two10_outer/f_hybrid_policy.py', 'controllers/two10_outer/f_parent_perception.py', 'controllers/two10_outer/f_parent_policy.py', 'controllers/two10_outer/f_parent_rule_controller.py', 'controllers/two10_outer/f_source_controller.py', 'controllers/two10_outer/f_source_perception.py', 'controllers/two10_outer/path_feasibility.py', 'controllers/two10_outer/perception.py', 'controllers/two10_outer/placement_audit.py', 'controllers/two10_outer/policy.py', 'controllers/two10_outer/rule_controller.py', 'controllers/two10_outer/source_geometry.py', 'controllers/two10_source1/__init__.py', 'controllers/two10_source1/b2_supervisor.py', 'controllers/two10_source1/d_supervisor.py', 'controllers/two10_source1/path_feasibility.py', 'controllers/two10_source1/perception.py', 'controllers/two10_source1/placement_audit.py', 'controllers/two10_source1/policy.py', 'controllers/two10_source1/public_visibility.py', 'controllers/two10_source1/rule_controller.py', 'controllers/two10_source1/source_view.py', 'controllers/two10_source1/target_occupancy.py', 'controllers/two10_source1/target_registration.py', 'controllers/two5_inner/__init__.py', 'controllers/two5_inner/inner_source_broad.py', 'controllers/two5_inner/inner_source_view.py', 'controllers/two5_inner/inner_target_observation.py', 'controllers/two5_inner/observation_path.py', 'controllers/two5_inner/perception.py', 'controllers/two5_inner/placement_audit.py', 'controllers/two5_inner/policy.py', 'controllers/two5_inner/public_visibility.py', 'controllers/two5_inner/rule_controller.py', 'controllers/two5_inner/source_bootstrap.py', 'controllers/two5_inner/target_vision.py', 'controllers/two5_outer/__init__.py', 'controllers/two5_outer/b2_supervisor.py', 'controllers/two5_outer/f_hybrid_policy.py', 'controllers/two5_outer/f_parent_perception.py', 'controllers/two5_outer/f_parent_policy.py', 'controllers/two5_outer/f_parent_rule_controller.py', 'controllers/two5_outer/f_source_controller.py', 'controllers/two5_outer/f_source_perception.py', 'controllers/two5_outer/path_feasibility.py', 'controllers/two5_outer/perception.py', 'controllers/two5_outer/placement_audit.py', 'controllers/two5_outer/policy.py', 'controllers/two5_outer/rule_controller.py', 'controllers/two5_outer/source_geometry.py', 'controllers/two5_source1/__init__.py', 'controllers/two5_source1/e_source_view.py', 'controllers/two5_source1/legacy/__init__.py', 'controllers/two5_source1/legacy/b2_supervisor.py', 'controllers/two5_source1/legacy/d_supervisor.py', 'controllers/two5_source1/legacy/path_feasibility.py', 'controllers/two5_source1/legacy/perception.py', 'controllers/two5_source1/legacy/placement_audit.py', 'controllers/two5_source1/legacy/policy.py', 'controllers/two5_source1/legacy/rule_controller.py', 'controllers/two5_source1/path_feasibility.py', 'controllers/two5_source1/policy.py', 'controllers/two5_source1/public_ik.py', 'controllers/two5_source1/repair_costs.py', 'controllers/two5_source1/slot_audit.py', 'controllers/two5_source1/source_pretrial.py', 'controllers/two5_source1/target_local_projection.py', 'controllers/two5_source1/target_vision.py', 'controllers/two5_source1/terminal_controller.py']
