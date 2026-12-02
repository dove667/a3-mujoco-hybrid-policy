"""A completed public visual attempt can trigger retry without waiting for source damage."""
import importlib
import importlib.util
from test_overlapping_source_retry import setup


def helper_type():
    assert importlib.util.find_spec("first_source_retry") is not None, "Missing first-attempt retry helper"
    return importlib.import_module("first_source_retry").FirstSourceRetryWindows


def create():
    helper,control,events,_=setup(helper_type())
    return helper,control,events


def test_first_completed_attempt_selects_adjacent_window():
    helper,control,events=create()
    control.batch_reports=control.batch_reports[:1]
    request=control.perception_request()
    assert request["planned_indices"]==list(range(28,33))
    assert events[-1]["minimum_failed_attempts"]==1
    assert len(events[-1]["failed_attempts"])==1


def test_no_failed_report_preserves_window():
    helper,control,events=create()
    control.batch_reports=[]
    assert control.perception_request()["planned_indices"]==list(range(27,32))
    assert not events


def test_verified_payload_never_triggers_source_retry():
    helper,control,events=create()
    control.batch_reports=control.batch_reports[:1]
    control.batch_reports[0]["grasp_verified"]=True
    assert control.perception_request()["planned_indices"]==list(range(27,32))
    assert not events


def test_force_contact_preserves_window():
    helper,control,events=create()
    control.batch_reports=control.batch_reports[:1]
    control._obs["observation.force"][12]=.3
    assert control.perception_request()["planned_indices"]==list(range(27,32))
    assert not events


def test_unclassified_failure_preserves_window():
    helper,control,events=create()
    control.batch_reports=control.batch_reports[:1]
    control.batch_reports[0]["reason"]="placement failed"
    assert control.perception_request()["planned_indices"]==list(range(27,32))
    assert not events


def test_current_or_reserved_cells_are_not_reused():
    helper,control,events=create()
    control.batch_reports=control.batch_reports[:1]
    control.completed_indices=[32]
    request=control.perception_request()
    assert not set(request["planned_indices"]).intersection(control.completed_indices)
