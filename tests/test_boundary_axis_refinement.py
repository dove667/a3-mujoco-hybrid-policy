"""Resolve a 90-degree neural alias only when the rectangle exposes a long axis."""
import numpy as np
import pytest

from boundary_axis_refinement import rectangle_axis
from target_scene_refinement import angle_distance


def rectangle(width, height, angle):
    points = np.asarray([[-width/2,-height/2],[width/2,-height/2],
                         [width/2,height/2],[-width/2,height/2]])
    rotation = np.asarray([[np.cos(angle),-np.sin(angle)],
                           [np.sin(angle),np.cos(angle)]])
    return points @ rotation.T


def test_elongated_box_overrules_perpendicular_coarse_axis():
    truth = -np.pi / 3
    yaw, source = rectangle_axis(rectangle(.14, .08, truth), truth + np.pi / 2)
    assert angle_distance(yaw, truth) < 1e-12
    assert source == "observed_long_axis"


def test_square_retains_coarse_axis_disambiguation():
    truth = -.7
    prior = truth + np.pi / 2
    yaw, source = rectangle_axis(rectangle(.12, .12, truth), prior)
    assert angle_distance(yaw, prior) < 1e-12
    assert source == "coarse_rgb_axis_for_near_square"


def test_near_square_keeps_model_instead_of_arbitrary_long_side():
    prior = .2
    yaw, source = rectangle_axis(rectangle(.125, .12, .2 + np.pi / 2), prior)
    assert angle_distance(yaw, prior) < 1e-12
    assert source == "coarse_rgb_axis_for_near_square"


def test_degenerate_geometry_rejected():
    with pytest.raises(ValueError):
        rectangle_axis(np.zeros((4, 2)), 0.)
