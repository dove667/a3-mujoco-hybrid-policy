"""Score one actual payload using offline per-target identity and retention labels."""

from statistics import fmean


def identity_set(values):
    items = list(values)
    if any(type(v) is not int or v < 0 for v in items) or len(set(items)) != len(items):
        raise ValueError("Cookie identities must be unique nonnegative integers")
    return set(items)


def target_sets(values):
    targets = [identity_set(items) for items in values]
    if not targets or sum(map(len, targets)) != len(set().union(*targets)):
        raise ValueError("Each valid cookie must belong to exactly one target")
    return targets


def stable_packet_return(
    frames,
    *,
    packet_ids,
    prior_ids_by_target,
    intended_target,
    requested_count,
    tail_steps=60,
):
    """Average delivery and signed retention over a fixed final settling window.

    Private labels stay in the offline learner. The commanded target and quantity
    originate in the public actor plan. No terminal success bonus hides a failed
    earlier package or replaces credit for its actual physical identities.
    """
    if (
        type(requested_count) is not int
        or requested_count <= 0
        or type(tail_steps) is not int
        or tail_steps <= 0
        or len(frames) < tail_steps
    ):
        raise ValueError("Require a complete positive settling window and quantity")
    packet = identity_set(packet_ids)
    prior = target_sets(prior_ids_by_target)
    if type(intended_target) is not int or not 0 <= intended_target < len(prior):
        raise ValueError("Intended target is outside the declared target set")
    new_packet = packet - set().union(*prior)
    delivered, lost = [], []
    for frame in frames[-tail_steps:]:
        current = target_sets(frame["valid_ids_by_target"])
        if len(current) != len(prior):
            raise ValueError("Target identity/order changed during the window")
        delivered.append(
            min(1.0, len(new_packet & current[intended_target]) / requested_count)
        )
        lost.append(
            sum(len(old - now) for old, now in zip(prior, current, strict=True))
            / requested_count
        )
    delivery_credit, prior_loss = fmean(delivered), fmean(lost)
    quantity_mismatch = abs(len(packet) - requested_count) / requested_count
    return {
        "return": delivery_credit - prior_loss - quantity_mismatch,
        "new_delivery_credit": delivery_credit,
        "prior_loss": prior_loss,
        "quantity_mismatch": quantity_mismatch,
        "measured_frames": tail_steps,
        "requested_count": requested_count,
        "actual_payload_count": len(packet),
        "intended_target": intended_target,
        "prior_count": sum(map(len, prior)),
        "minimum_delivered_fraction": min(delivered),
        "maximum_prior_loss_fraction": max(lost),
    }
