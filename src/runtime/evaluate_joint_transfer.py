"""Dispatch checked 2×5 alignment and 2×10 final placement behind one entry point."""

from evaluate_integrated_local_gap import IntegratedLocalGap
from evaluate_two10_final_seat import IntegratedFinalSeat


class IntegratedJointTransfer(IntegratedLocalGap, IntegratedFinalSeat):
    """Use public instructions to select the native branch, with both guarded updates."""
