"""Test target-wall clearance after the original 2×5 approach finishes."""

import evaluate_integrated as evaluation
from evaluate_two5_inward_deposit import InwardDepositPolicy


class DescendInsetPolicy(InwardDepositPolicy):
    def adjust_deposit(self, geometry, deposit):
        if deposit is not None and deposit.phase == "descend":
            super().adjust_deposit(geometry, deposit)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = DescendInsetPolicy
    evaluation.main()
