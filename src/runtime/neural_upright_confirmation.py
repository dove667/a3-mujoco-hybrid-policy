"""Require complete public wrist regions before accepting an upright refit."""


def confirms_upright(score, cutoff, expected_count):
    objects = score.get("objects", [])
    return (
        score.get("state") == "measured"
        and len(objects) == expected_count
        and expected_count > 0
        and all(
            row["in_frame_fraction"] >= 0.8
            and row["visible_pixels"] >= max(6, 0.8 * row["projected_pixels"])
            and row["visible_upright_mean"] is not None
            and row["visible_upright_mean"] >= cutoff
            for row in objects
        )
    )
