"""Select complete source plans supported by both existence and posture models."""

import numpy as np
from confidence_source_windows import select_confident_packets


def _plan(presence, packets):
    for threshold in (0.95, 0.90):
        chosen = select_confident_packets(presence, packets, threshold)
        if chosen:
            return chosen, threshold
    return [], 0.90


def select_ready_packets(presence, posture, packets, posture_threshold=0.85):
    p, u = np.asarray(presence, dtype=float), np.asarray(posture, dtype=float)
    if (
        p.shape != (80,)
        or u.shape != (80,)
        or not np.isfinite(p).all()
        or not np.isfinite(u).all()
        or np.any((p < 0) | (p > 1))
        or np.any((u < 0) | (u > 1))
        or not 0 < posture_threshold < 1
    ):
        raise ValueError("Require80 finite presence and posture probabilities")
    unrestricted, old_threshold = _plan(p, packets)
    # This vector only limits candidate windows; raw presence remains unchanged.
    eligible = np.where(u >= posture_threshold, p, 0)
    ready, ready_threshold = _plan(eligible, packets)
    chosen = ready if ready else unrestricted
    return chosen, {
        "event": "initial_public_source_readiness_plan",
        "applied": bool(ready),
        "changed": chosen != unrestricted,
        "reason": "complete_readiness_supported_plan"
        if ready
        else "no_complete_readiness_supported_plan",
        "unrestricted_groups": unrestricted,
        "selected_groups": chosen,
        "posture_threshold": posture_threshold,
        "used_presence_threshold": ready_threshold if ready else old_threshold,
        "selected_posture_minima": [float(u[g["indices"]].min()) for g in chosen],
        "input_contract": "Public RGB presence and posture models; no source truth or evaluation task ID",
    }
