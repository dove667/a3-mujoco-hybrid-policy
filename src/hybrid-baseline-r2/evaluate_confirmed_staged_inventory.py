"""Use active window confirmation and high approach together in a paired test."""

from evaluate_confirmed_inventory_windows import IntegratedConfirmedInventoryWindows
from evaluate_staged_inventory_approach import IntegratedStagedInventoryApproach


class IntegratedConfirmedStagedInventory(
    IntegratedConfirmedInventoryWindows,
    IntegratedStagedInventoryApproach,
):
    """Confirm unlabelled source groups before approaching their first window."""
