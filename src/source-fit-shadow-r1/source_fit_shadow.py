"""Compare a learned X template while returning the original visual evidence."""

import numpy as np
from source_x_bound import grid_group_xy

NEAR_STAGES = {"ALIGN_APPROACH", "LOCAL_ALIGN", "ALIGN_OBSERVE", "ALIGN_RETURN"}
FIT_FIELDS = (
    "center",
    "confidence",
    "tilt_deg",
    "tilt_verified",
    "edge_residual_px",
    "position_error_m",
)


def template_with_rgb_x(centers, indices, endpoints):
    centers = np.asarray(centers)
    ids = np.asarray(indices)
    if (
        centers.shape != (80, 3)
        or not np.isfinite(centers).all()
        or ids.shape != (5,)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids[0] < 0
        or ids[-1] >= 80
        or not np.array_equal(ids, np.arange(ids[0], ids[0] + 5))
        or ids[0] // 20 != ids[-1] // 20
    ):
        raise ValueError("Require one complete five-position source template")
    target = grid_group_xy(
        endpoints,
        int(ids[0] // 20 + 1),
        int(ids[0] % 20),
        5,
        0.0088333333333333,
    )
    changed = centers.copy()
    changed[ids, 0] += target[0] - centers[ids, 0].mean()
    return changed, float(target[0])


def fit_record(fitted):
    if fitted is None:
        return None
    return {name: fitted[name] for name in FIT_FIELDS if name in fitted}


class SourceFitShadow:
    """The second fit has private template storage and cannot replace the first."""

    def __init__(self, original, pure_fit, endpoints, probability, emit):
        self.original = original
        self.pure_fit = pure_fit
        self.endpoints = np.asarray(endpoints).copy()
        self.probability = probability
        self.emit = emit

    def fit(
        self,
        vision,
        observation,
        cameras,
        centers,
        indices,
        source_error,
        allow_tilt=True,
    ):
        raw = self.original(
            vision, observation, cameras, centers, indices, source_error, allow_tilt
        )
        stage = getattr(vision, "v6_request_stage", "")
        row = {
            "vision_step": vision.step,
            "stage": stage,
            "indices": np.asarray(indices).tolist(),
            "raw_fit": fit_record(raw),
            "source_error_m": source_error,
            "allow_tilt": allow_tilt,
            "returned_evidence": "original object",
        }
        probability = self.probability()
        pads = np.asarray(observation["observation.force"])[12:14]
        reason = None
        if stage not in NEAR_STAGES:
            reason = "outside_near_source_stage"
        elif probability is None:
            reason = "initial_presence_not_available"
        elif pads.shape != (2,) or not np.isfinite(pads).all() or max(pads) >= 0.12:
            reason = "not_public_no_contact"
        else:
            try:
                candidate, anchor = template_with_rgb_x(
                    centers, indices, self.endpoints
                )
                p = np.asarray(probability)
                if p.shape != (80,) or not np.isfinite(p).all():
                    reason = "invalid_initial_presence"
                elif float(p[indices].min()) < 0.95:
                    reason = "window_not_confirmed_at95"
                else:
                    fitted = self.pure_fit(
                        vision,
                        observation,
                        cameras,
                        candidate,
                        indices,
                        source_error,
                        allow_tilt,
                    )
                    row.update(
                        status="compared",
                        public_pads_n=pads.tolist(),
                        minimum_initial_presence=float(p[indices].min()),
                        RGB_x_anchor_m=anchor,
                        original_template_mean_xy=np.asarray(centers)[indices, :2]
                        .mean(0)
                        .tolist(),
                        template_x_shift_mm=1000
                        * (anchor - np.asarray(centers)[indices, 0].mean()),
                        shadow_fit=fit_record(fitted),
                    )
            except Exception as error:
                row.update(status="shadow_error", error=repr(error))
        if reason is not None:
            row.update(status="skipped", reason=reason)
        self.emit(row)
        return raw
