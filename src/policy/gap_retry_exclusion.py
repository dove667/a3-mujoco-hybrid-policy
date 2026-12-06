"""Share failures established by measured gap recovery with observation retries."""

from dual_target_continuation import install_base_geometry_hook
from integrated_box_recovery import IntegratedBoxRecovery
from multitarget_policy import configured
from occupancy_model import confirmed_windows
from variable_neural_geometry import packet_indices


class GapRetryExclusion(IntegratedBoxRecovery):
    """Keep the native retry ranking while excluding the measured gap window."""

    def maybe_switch_gap_window(self, observation):
        retry = self.observation_retry
        control = None if retry is None else retry.control
        geometry = getattr(self, "variable_geometry_helper", None)
        eligible = (
            control is not None and geometry is not None and geometry.control is control
            and self.gap_replacement_batch is None and not self.slow_only_replaced_gap_batch
        )
        previous = packet_indices(control) if eligible else None
        super().maybe_switch_gap_window(observation)
        if not previous or self.gap_replacement_batch != control.batch_index:
            return

        failed_slots = set(previous)
        windows = confirmed_windows(retry.helper.probability, 5, .95)
        excluded = {tuple(window["indices"]) for window in windows
                    if failed_slots.intersection(window["indices"])}
        excluded.add(tuple(previous))
        retry.helper.failed_windows.update(excluded)
        self.emit_neural({
            "event": "exclude_confirmed_gap_from_observation_retry",
            "batch": control.batch_index,
            "failed_indices": list(previous),
            "excluded_windows": [list(window) for window in sorted(excluded)],
        })


def make_candidate():
    install_base_geometry_hook()
    return configured(GapRetryExclusion)
