"""Run the earlier source combination under the current public instruction."""
import first_retry_policy
import unified_visual_capacity_policy


def make_reference():
    unified_visual_capacity_policy.UNIFIED_PROMPT = "Fill in the box"
    return first_retry_policy.make_grid_retry()
