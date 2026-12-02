"""Compose the tested two-cookie route and the five-cookie RGB source check."""

import evaluate_integrated as evaluation
from evaluate_candidate_v2 import CandidateV2
from evaluate_five_first_source import FiveFirstSourcePolicy
from evaluate_integrated import IntegratedPolicy


class CandidateV3(CandidateV2, FiveFirstSourcePolicy):
    def __init__(self, checkpoint, device):
        IntegratedPolicy.__init__(self, checkpoint, device)


if __name__ == "__main__":
    evaluation.IntegratedPolicy = CandidateV3
    evaluation.main()
