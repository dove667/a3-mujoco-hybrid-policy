"""Compose small-box source geometry and large-box first-precontact target geometry."""

from small_grid_policy import make_candidate as make_small_grid_candidate
from precontact_target_policy import fit_boxes_with_precontact_prior
from v10_leaves_17e0363838a9.two10_inner.perception import VisionEstimator


def make_candidate():
    VisionEstimator._fit_boxes = fit_boxes_with_precontact_prior
    return make_small_grid_candidate()
