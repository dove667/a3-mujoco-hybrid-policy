"""Apply declared confidence gates to one bounded neural-geometry helper."""


def set_confidence_gate(helper, presence, upright, emit):
    if not (0 < presence < 1 and 0 < upright < 1):
        raise ValueError("Require confidence thresholds strictly between0 and1")
    helper.presence_threshold = presence
    helper.upright_threshold = upright
    emit(
        {
            "event": "configure_public_neural_source_confidence_gate",
            "presence_threshold": presence,
            "upright_threshold": upright,
            "scope": "This helper only; native motion/contact/width/trial checks unchanged",
        }
    )
