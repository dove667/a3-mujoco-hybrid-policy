"""Install large-source recovery from public observations, without initial-plan gating."""
from first_source_retry import FirstSourceRetryWindows


def install_public_failure_retry(policy, control):
    """Attach recovery; the helper changes requests only after a safe empty attempt."""
    if (not policy.started or policy.events[0]["capacity"] != 20
            or control is None or getattr(policy, "first_source_retry", None) is not None):
        return False
    probability = next(
        (event["probability"] for event in policy.events
         if event.get("event") == "initial_rgb_source_occupancy"),
        None,
    )
    if probability is None:
        return False
    policy.first_source_retry = FirstSourceRetryWindows(
        control, probability, policy.events.append,
    )
    policy.events.append({
        "event": "enable_source_retry_from_public_failures",
        "basis": "Learned RGB occupancy and later safe classified visual failures",
        "requires_initial_replan": False,
        "selection_threshold": .95,
        "minimum_failed_attempts": 1,
        "scope": "Source recovery only; existing geometry, grip and placement checks retained",
    })
    return True
