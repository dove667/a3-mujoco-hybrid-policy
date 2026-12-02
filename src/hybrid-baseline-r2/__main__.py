"""Snapshot imported research modules and their original paths for consolidation."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from course_policy import make_baseline


def main():
    destination = Path(sys.argv[1])
    destination.mkdir(exist_ok=False)
    policy = make_baseline()
    policy.close()
    modules = []
    for name, module in sorted(sys.modules.copy().items()):
        location = getattr(module, "__file__", None)
        if location is None:
            continue
        original = Path(location).resolve()
        if not str(original).startswith("/data1/zsh/a3-moe-act-scratch-20261118/"):
            continue
        if original.suffix != ".py":
            continue
        relative = Path(*name.split("."))
        relative = (
            relative / "__init__.py"
            if original.name == "__init__.py"
            else relative.with_suffix(".py")
        )
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        modules.append(
            {
                "module": name,
                "original": str(original),
                "path": str(relative),
                "sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            }
        )
    (destination / "source-manifest.json").write_text(
        json.dumps(
            {
                "scope": "constructor import closure; dynamic action-time imports require runtime verification",
                "modules": modules,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"modules": len(modules), "destination": str(destination)}))


if __name__ == "__main__":
    main()
