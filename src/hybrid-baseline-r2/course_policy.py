"""Expose the frozen public-observation baseline to the official course runner."""

import os

from recorded_handoff_search import RecordedHandoffSearch


def make_baseline():
    """Construct the existing controller without a simulator environment handle."""
    return RecordedHandoffSearch(os.environ["A3_ACT_CHECKPOINT"], "cpu")
