"""Replace one legacy X prediction without changing Y, inputs or bypassed requests."""

import importlib
import importlib.util
import numpy as np
import pytest


def implementation():
    assert importlib.util.find_spec("source_grid_x_anchor") is not None, (
        "Missing gated source-grid anchor replacement"
    )
    return importlib.import_module("source_grid_x_anchor").SourceGridXAnchor


class Anchor:
    @property
    def env(self):
        raise AssertionError("No episode environment is available")

    def group_xy(self, column, start, count):
        self.last = np.array([.18,.31])
        return self.last


def setup():
    anchor=Anchor()
    events=[]
    helper=implementation()(anchor,np.array([.06,.24,.24,.24]),np.full(80,.999),events.append)
    return helper,anchor,events


def test_replaces_only_x_and_leaves_original_array_untouched():
    helper,anchor,events=setup()
    result=anchor.group_xy(2,8,5)
    assert result[0]==pytest.approx(.12)
    assert result[1]==.31
    np.testing.assert_array_equal(anchor.last,[.18,.31])
    assert events[0]["original_xy"]==[.18,.31]
    assert events[0]["replaced_x"]==pytest.approx(.12)


def test_uncertain_source_window_is_exact_passthrough():
    helper,anchor,events=setup()
    helper.probability[28]=.8
    result=anchor.group_xy(2,8,5)
    assert result is anchor.last
    assert not events


def test_invalid_window_is_not_modified():
    helper,anchor,events=setup()
    result=anchor.group_xy(2,19,5)
    assert result is anchor.last
    assert not events


def test_restore_and_repeated_proposal_logging():
    helper,anchor,events=setup()
    anchor.group_xy(2,8,5)
    anchor.group_xy(2,8,5)
    assert len(events)==1
    helper.restore()
    result=anchor.group_xy(2,8,5)
    np.testing.assert_array_equal(result,[.18,.31])
