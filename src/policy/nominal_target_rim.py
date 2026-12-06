"""Fit the nominal target rim to the calibrated public RGB projection."""

from itertools import product

import cv2
import numpy as np


SAMPLES_PER_EDGE = 17
GRADIENT_SAMPLE_OFFSET_M = .003
RIM_SEARCH_STEP_M = .0015


def sample_rim_edges(outer_half_size):
    horizontal, vertical = outer_half_size
    length = np.linspace(-.8, .8, SAMPLES_PER_EDGE)
    boundary = np.array([
        np.column_stack((np.full_like(length, horizontal), vertical * length)),
        np.column_stack((np.full_like(length, -horizontal), vertical * length)),
        np.column_stack((horizontal * length, np.full_like(length, vertical))),
        np.column_stack((horizontal * length, np.full_like(length, -vertical))),
    ])
    normals = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])[:, None, :]
    return np.stack((boundary - normals * GRADIENT_SAMPLE_OFFSET_M,
                     boundary + normals * GRADIENT_SAMPLE_OFFSET_M))


def place_templates(local_xy, poses, height):
    away = local_xy.reshape(-1, 2)
    cosine = np.cos(poses[:, 2, None])
    sine = np.sin(poses[:, 2, None])
    x = poses[:, 0, None] + cosine * away[:, 0] - sine * away[:, 1]
    y = poses[:, 1, None] + sine * away[:, 0] + cosine * away[:, 1]
    return np.stack((x, y, np.full_like(x, height)), axis=-1)


def sample_colors(image, camera, points):
    position = (points - camera["pos"]) @ camera["rotation"]
    height, width = image.shape[:2]
    focal = height / 2 / np.tan(np.deg2rad(camera["fovy"]) / 2)
    depth = np.maximum(-position[..., 2], .00001)
    x = ((width - 1) / 2 + focal * position[..., 0] / depth).astype(np.float32)
    y = ((height - 1) / 2 - focal * position[..., 1] / depth).astype(np.float32)
    lightness = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255
    return cv2.remap(lightness, x, y, cv2.INTER_LINEAR).reshape(
        len(points), 2, 4, SAMPLES_PER_EDGE)


def fit_rim(images, camera, center, yaw, geometry, *, require_four_edges=False):
    x_offsets = np.arange(-10, 11) * RIM_SEARCH_STEP_M
    y_offsets = x_offsets
    if require_four_edges:
        x_offsets = np.arange(-8, 9) * RIM_SEARCH_STEP_M
        y_offsets = np.arange(-16, 17) * RIM_SEARCH_STEP_M
    yaw_offsets = np.deg2rad([-4, -2, 0, 2, 4])
    pose_hypotheses = np.asarray(list(product(x_offsets, y_offsets, yaw_offsets))) + np.r_[center, yaw]
    half_size, rim_height = geometry
    points = place_templates(sample_rim_edges(half_size), pose_hypotheses, rim_height)
    gradient_per_view = []
    for image in images:
        color = sample_colors(image, camera, points)
        gradient = np.clip(np.abs(color[:, 0] - color[:, 1]), 0, .23)
        gradient_per_view.append(gradient)
    # Occlusion varies between the initial image and the approach. Scoring
    # each edge separately prevents one strong fixture edge dominating a fit.
    combined = np.max(np.stack(gradient_per_view), axis=0)
    edge_scores = np.median(combined, axis=2)
    prior = np.linalg.norm(pose_hypotheses[:, :2] - center, axis=1)
    if require_four_edges:
        supported = (edge_scores[:, :2].min(axis=1) >= .12) & (edge_scores[:, 2:].min(axis=1) >= .09)
        if not np.any(supported):
            return None
        scores = np.where(supported, edge_scores.mean(axis=1) - .6 * prior, -np.inf)
    else:
        scores = np.sort(edge_scores, axis=1)[:, -3:].mean(axis=1) - .9 * prior
    winner = int(np.argmax(scores))
    separation = np.linalg.norm(pose_hypotheses[:, :2] - pose_hypotheses[winner, :2], axis=1)
    alternatives = scores[(separation >= .004) & np.isfinite(scores)]
    margin = scores[winner] - alternatives.max() if alternatives.size else 0.
    return {
        "center_xy_m": pose_hypotheses[winner, :2].tolist(),
        "yaw_rad": float(pose_hypotheses[winner, 2]),
        "edge_scores": edge_scores[winner].tolist(),
        "score_margin": float(margin),
    }
