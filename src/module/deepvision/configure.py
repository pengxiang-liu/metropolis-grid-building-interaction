# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Compose complete training configurations without importing PyTorch."""

import re

from copy import deepcopy
from pathlib import Path

import yaml


TASKS = ("cy", "ut", "ht", "fp", "es")
YAML_DIR = Path(__file__).resolve().parent / "yaml"


# ----------------------------------------------------------------------- #
# Load a YAML configuration by name.
def _load_yaml(name):
    with (YAML_DIR / f"{name}.yaml").open(encoding = "utf-8") as stream:
        return yaml.safe_load(stream)


# ----------------------------------------------------------------------- #
# Validate the city name and task identifier.
def _validate_selectors(city, task):
    if not isinstance(city, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", city):
        raise ValueError("City must be a name such as Beijing or Hong_Kong.")
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; choose from {', '.join(TASKS)}.")


# ----------------------------------------------------------------------- #
# Recursively merge overrides into the base configuration.
def _merge(base, overrides):
    """Merge into a fresh config, copying override values to keep them independent."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


# ----------------------------------------------------------------------- #
# Recursively expand string templates using the supplied context.
def _fill_templates(value, context):
    if isinstance(value, dict):
        return {key: _fill_templates(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill_templates(item, context) for item in value]
    if isinstance(value, str):
        return value.format_map(context)
    return value


# ----------------------------------------------------------------------- #
# Apply defaults and validate the city and task selectors.
def resolve_task(city = None, task = None):
    """Resolve city and task selectors, applying defaults and validation."""
    city = city if city is not None else "Hong_Kong"
    task = task if task is not None else "es"
    _validate_selectors(city, task)
    return city, task


# ----------------------------------------------------------------------- #
# Build a complete training configuration with optional overrides.
def build_config(city: str, task: str, overrides: dict | None = None,
                 map_service: str | None = None, 
                 map_feature: str | None = None,
                 network: str | None = None,
                 backbone: str | None = None) -> dict:
    """Build an independent, fully expanded configuration dictionary.

    Args:
    - city (str): City directory/profile name, e.g. "Hong_Kong".
    - task (str): One of cy, ut, ht, fp or es.
    - overrides (dict | None): Nested configuration overrides applied last.
    - map_service (str | None): Training imagery source; defaults to ESRI.
    - map_feature (str | None): Footprint feature name; None uses building.
    - network (str | None): Network family; None uses the task default.
    - backbone (str | None): Backbone variant; None uses the network default.

    The result retains the training/checkpoint schema; template metadata is
    consumed here. Data paths remain relative to the project working directory.
    """
    _validate_selectors(city, task)
    assert map_service is not None, "Map service must be specified."
    assert map_feature is not None, "Map feature must be specified."
    preset = _load_yaml(f"task/{task}")
    meta = preset.pop("meta")
    if network is not None:
        meta["network"] = network
        preset["basic"]["backbone"] = {
            "resnet": "resnet50", "swin": "swin_v2_b",
            "vae": "resnet_vae"
        }.get(network, preset["basic"]["backbone"])
    if backbone is not None:
        preset["basic"]["backbone"] = backbone
    cfg = _merge(_load_yaml("base"), preset)
    cfg["network"] = _load_yaml(f"network/{meta['network']}")
    cfg["dataset"] = {
        f"metropolis_{task}": _load_yaml(f"dataset/{meta['dataset']}")
    }
    # use conservative fine-tuning settings for Swin
    if meta["network"] == "swin" and task in ("ut", "cy", "ht"):
        cfg["optimizer"]["lr"] = 0.0001
        cfg["scheduler"]["warm_up_epochs"] = 5
    context = {
        **meta, "city": city, "city_slug": city.lower(), "task": task,
        "map_service": map_service, "map_feature": map_feature
    }
    cfg = _fill_templates(cfg, context)
    if task in ("ut", "cy", "ht"):
        cfg["output"]["folder"] += f"/{map_service}"
    if task == "fp":
        cfg["output"]["folder"] += f"/{map_feature}"
    return _merge(cfg, overrides) if overrides is not None else cfg
