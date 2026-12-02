"""Evaluate the tested source and second-deposit updates together."""

import evaluate_integrated as evaluation
from evaluate_candidate_v3 import CandidateV3
from evaluate_release_width import ReleaseWidthPolicy


class CandidateV4(CandidateV3, ReleaseWidthPolicy):
    """Use limited release travel after sustained bilateral unloading."""


if __name__ == "__main__":
    evaluation.IntegratedPolicy = CandidateV4
    evaluation.main()
