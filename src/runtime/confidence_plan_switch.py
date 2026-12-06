"""Keep original planning unless the large-packet confidence strategy is enabled."""

from confidence_source_windows import select_confident_packets


def select_initial_plan(probability, packets, threshold, original, enabled):
    previous = original(probability, packets, threshold)
    if not enabled or packets != 4 or threshold != 0.95:
        return previous, None
    chosen = select_confident_packets(probability, packets, 0.95)
    used_threshold = 0.95
    if not chosen:
        chosen = select_confident_packets(probability, packets, 0.90)
        used_threshold = 0.90
    changed = chosen != previous
    event = dict(
        event="initial_rgb_confidence_source_plan",
        changed=changed,
        original_groups=previous,
        selected_groups=chosen,
        strict_threshold=0.95,
        used_threshold=used_threshold,
        confidence_saturation_cap=0.999,
        selection="Exact disjoint four-packet plan maximizing capped log RGB confidence",
        input_contract="Public initial RGB source probabilities, own packet count and nominal source lattice only",
    )
    return (chosen if changed else previous), event
