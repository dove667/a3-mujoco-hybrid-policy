"""Ablate immediate unilateral retreat on top of the frozen pose candidate."""

from contact_debounce import ContactPersistence


def make_candidate():
    from evaluate_two10_early_contact_retreat import EarlyContactRetreat
    from frozen_delta_held_policy import make_candidate as build_frozen_candidate

    original = EarlyContactRetreat.act_with_contact_retreat
    if getattr(original, "_public_persistence_installed", False):
        raise RuntimeError("Use one policy instance per isolated evaluation process")
    holder = {}

    def act_with_persistent_contact(self, observation, scene):
        control = self.controller
        pads = control._touch(observation)
        gate = getattr(self, "_public_contact_persistence", None)
        if gate is None:
            gate = self._public_contact_persistence = ContactPersistence()
        eligible = (
            not self.retreating
            and control.stage == "DESCEND"
            and not control._repairing
            and control.batch_index > 0
            and control.batch_index not in self.retreated_batches
            and bool(control._source_path)
            and control.remaining_steps >= 120
        )
        decision = gate.update(
            (control.batch_index, control.stage),
            control.total_steps,
            self.previous_max_force,
            pads,
            eligible,
        )
        if decision == "defer":
            # Suppress only this first onset; the inherited descent/stall guard still runs.
            self.previous_max_force = float(max(pads))
        elif decision == "confirm":
            # Re-arm the inherited onset detector after sustained contact.
            self.previous_max_force = 0.0
        if decision != "unchanged":
            holder["policy"].events.append(
                {
                    "event": "public_contact_retreat_debounce",
                    "decision": decision,
                    "batch": control.batch_index,
                    "controller_step": control.total_steps,
                    "phase": control.stage,
                    "pads_n": [float(x) for x in pads],
                    "samples_required": 2,
                    "input_contract": "public fingertip force and controller phase/history",
                }
            )
        return original(self, observation, scene)

    act_with_persistent_contact._public_persistence_installed = True
    EarlyContactRetreat.act_with_contact_retreat = act_with_persistent_contact
    policy = build_frozen_candidate()
    holder["policy"] = policy
    return policy
