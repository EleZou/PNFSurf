"""Shared access to fixed mesh settings for the exterior benchmarks."""
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs/mesh/outdoor.json"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def settings(profile):
    config = load(CONFIG)
    dataset, scene, branch = (profile[key] for key in ("dataset", "scene", "backbone"))
    if dataset == "tnt":
        return config["tnt"]["scenes"][scene][branch], config["tnt"]["postprocess"]
    if dataset == "mip360":
        quality = config["mip360"]
        order = quality["gap_completion"]
        gap_completion = dict(enabled=order["enabled"],
                              after_fragment_cleanup=scene in order["after_fragment_cleanup"][branch])
        return {"resolution_divisor": quality["render_resolution_divisor"][profile["group"]],
                "checkpoint": quality["checkpoint"]}, dict(quality, gap_completion=gap_completion)
    raise ValueError(f"Unsupported mesh dataset {dataset}")
