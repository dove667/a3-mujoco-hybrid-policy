"""Verify software-rendered terminal observations without conflating native quota."""

from pathlib import Path

from native_case_closure import digest


def verify_terminal_result(result, native, runner_sha, initial_sha):
    if (
        result["status"] != "complete"
        or result["public_eef_force_error"] != [0, 0]
        or result["runner_sha256"] != runner_sha
        or result["initial_native_png_sha256"] != initial_sha
        or result["steps"] != native["steps"]
        or result["native_score"] != native["score"]
        or result["native_success"] != native["success"]
        or not any(
            name in result["renderer"].lower() for name in ("llvmpipe", "softpipe")
        )
    ):
        raise ValueError("Terminal source, physics or software renderer differs")
    images = result["terminal_images"]
    if len(images) != 3 or {r["camera"] for r in images} != {
        "front",
        "left_wrist",
        "right_wrist",
    }:
        raise ValueError("Terminal cameras differ")
    for row in images:
        if digest(Path(row["path"])) != row["sha256"]:
            raise ValueError("Terminal RGB content differs")
