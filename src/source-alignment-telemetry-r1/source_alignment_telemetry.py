"""Record the active public source alignment checks without changing commands."""

from math import isfinite


def finite_number(value):
    if value is None:
        return None
    number = float(value)
    return number if isfinite(number) else None


def measure_alignment(controller, local):
    geometry = getattr(controller, "_alignment_geometry", None)
    captured_at = geometry.get("controller_capture_step") if geometry is not None else None
    age = None if captured_at is None else int(controller.total_steps - captured_at)
    cached = age is not None and 0 <= age <= 30
    fields = {
        key: finite_number(local.get(key))
        for key in ("confidence", "relative_error_m", "broad_error_m", "opening_error_m",
                    "uncertainty_m", "gap_width_m", "gap_inner_width_m", "recommended_opening")
    }
    margins = None
    if cached:
        relative = fields["relative_error_m"]
        broad = fields["broad_error_m"]
        opening = fields["opening_error_m"]
        if relative is not None and broad is not None and opening is not None:
            # These defaults and inequalities are shared by the frozen alignment controllers.
            uncertainty = fields["uncertainty_m"] or 0.001
            gap = fields["gap_width_m"] or 0.006
            margins = {
                "relative_m": (gap - 0.001) / 2 - abs(relative) - uncertainty,
                "broad_m": 0.003 - abs(broad),
                "opening_m": 0.0008 - opening,
            }
    return {
        **fields,
        "controller_step": int(controller.total_steps),
        "batch_index": int(controller.batch_index),
        "phase": controller.stage,
        "observation_id": str(local.get("measurement_id", local.get("measurement_step"))),
        "state": local.get("state"),
        "cache_state": local.get("cache_state"),
        "captured_geometry_age": age,
        "used_cached_geometry": cached,
        "valid_for_alignment": bool(local.get("valid", False)),
        "actual_opening": finite_number(getattr(controller, "actual_opening", None)),
        "cached_gate_margins": margins,
    }


def install_source_alignment_telemetry(controller, emit):
    """Wrap the active instance so inherited native controller code stays frozen."""
    local_align = getattr(controller, "_local_align", None)
    alignment_now = getattr(controller, "_alignment_now", None)
    if not callable(local_align) or not callable(alignment_now):
        return None

    observations = []

    def observe(obs, scene):
        local = alignment_now(obs, scene)
        observations.append(measure_alignment(controller, local))
        return local

    def align(obs, scene):
        observations.clear()
        action = local_align(obs, scene)
        for sample in observations:
            emit({"event": "public_source_alignment_gate", **sample, "next_phase": controller.stage})
        return action

    controller._alignment_now = observe
    controller._local_align = align
    def restore():
        if controller._alignment_now is not observe or controller._local_align is not align:
            raise ValueError("Unexpected source alignment diagnostic wrapper")
        controller._alignment_now = alignment_now
        controller._local_align = local_align

    return restore
