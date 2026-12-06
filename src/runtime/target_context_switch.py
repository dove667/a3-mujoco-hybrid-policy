"""Keep the inner target fitter scoped to the currently selected public instance."""


def switch_target_context(transfer, *, previous, current):
    if previous == current or transfer is None:
        return False
    if getattr(transfer, "_inner_metric_target", None) is None:
        return False
    transfer._inner_metric_target = None
    return True
