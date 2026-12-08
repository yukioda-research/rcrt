"""Derive manuscript warning rules from the saved control intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def control_warnings(cell: dict) -> dict[str, bool | None]:
    """None means untested. The historical flags field used the level-and-target rule."""
    warnings = {"shifted_date": None, "post_target_only": None, "post_level_and_target": None}
    if cell["label"] in ("none", "undecidable"):
        return warnings
    fake = cell["control_fake_date"]
    if fake and fake["lower"] is not None:
        warnings["shifted_date"] = fake["lower"] > 0
    post = cell["control_post_boundary"]
    if post and post["n_valid_blocks"] >= 6 and post["lower"] is not None:
        warnings["post_target_only"] = post["lower"] > 0
        if post["level_lower"] is not None:
            warnings["post_level_and_target"] = warnings["post_target_only"] and post["level_lower"] > 0
    return warnings


def primary_flags(cell: dict) -> list[str]:
    warnings = control_warnings(cell)
    flags = []
    if warnings["shifted_date"]:
        flags.append("control_failed_fake_date")
    if warnings["post_target_only"]:
        flags.append("control_failed_post_boundary")
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_result", type=Path)
    models = json.loads(parser.parse_args().main_result.read_text())["models"]
    print(json.dumps({
        model: {country: control_warnings(cell) for country, cell in result["series"].items()}
        for model, result in models.items()
    }, indent=2))
