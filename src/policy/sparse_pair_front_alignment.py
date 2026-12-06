"""Estimate the source pair's along-row position from public front silhouettes."""

from itertools import product

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.two5_inner.target_vision import _project


def fit_pair_along_row(vision, camera, images, recent_count, center, half, yaw):
    rotation = Rotation.from_rotvec([0., 0., yaw]).as_matrix()
    corners = (np.asarray(list(product((-1., 1.), repeat=3))) * half) @ rotation.T
    masks = [vision._v6_color_mask(image) > 0 for image in images]
    scores = []
    kernel = np.ones((9, 9), dtype=np.uint8)
    for across, along in product(np.arange(-6, 7) * .001, np.arange(-11, 12) * .001):
        world = center + rotation @ [across, along, 0.] + corners
        projected, depth = _project(world, camera, images[0].shape)
        if min(depth) <= 0. or not np.isfinite(projected).all():
            continue
        hull = cv2.convexHull(np.rint(projected * 16).astype(np.int32))
        template = np.zeros(images[0].shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(template, hull, 1, shift=4)
        area = int(template.sum())
        if area < 70:
            continue
        near = cv2.dilate(template, kernel)
        matches = []
        for mask in masks:
            hit = np.count_nonzero(mask & template)
            union = area + np.count_nonzero(mask & near) - hit
            matches.append(hit / union)
        scores.append((along, matches))
    if not scores:
        return None
    recent, prior = [], []
    for index in range(len(images)):
        best = max(values[index] for _, values in scores)
        if best < .56:
            continue
        supported = [offset for offset, values in scores if values[index] >= best - .005]
        if np.ptp(supported) > .008:
            continue
        (recent if index < recent_count else prior).append(float(np.median(supported)))
    if not recent:
        return None
    offsets = recent.copy()
    if len(recent) == 1:
        offsets.extend(offset for offset in prior if abs(offset - recent[0]) <= .003)
    if len(offsets) < 2:
        return None
    shift = float(np.mean(offsets))
    if np.ptp(offsets) > .003 or not .002 <= abs(shift) <= .009:
        return None
    return shift * rotation[:, 1]
