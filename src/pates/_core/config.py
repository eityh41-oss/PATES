"""Configuration loading and override helpers.

A PATES road configuration contains top-level ``energy``, ``numerics``,
``fd_default`` and ``observables`` blocks plus a ``scenarios`` mapping. The
loader accepts YAML and JSON.
"""

import copy
import json
from pathlib import Path

import yaml

#: Scenario blocks and their keys that name input files.
_FILE_KEYS = {
    "time_varying_arrivals": ("file",),
    "per_path_arrival_soc": ("file",),
    "per_path_soc_distribution": ("file", "vehicle_soc_file", "vehicle_path_file"),
}


def load_config(path):
    """Load a config from a ``.yaml``/``.yml`` or ``.json`` file into a dict.

    A relative input file named in a scenario is taken from the directory of the
    config file if it exists there; other names are left as they are.
    """
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f) if str(path).endswith(".json") else yaml.safe_load(f)
    base = Path(path).resolve().parent
    scenarios = cfg.get("scenarios") if isinstance(cfg, dict) else None
    for sc in (scenarios.values() if isinstance(scenarios, dict) else ()):
        for block, keys in _FILE_KEYS.items():
            row = sc.get(block) if isinstance(sc, dict) else None
            for key in keys if isinstance(row, dict) else ():
                name = row.get(key)
                if isinstance(name, str) and not Path(name).is_absolute() and (base / name).exists():
                    row[key] = str(base / name)
    return cfg


def deep_merge(base, overrides):
    """Recursively merge ``overrides`` into a copy of ``base`` (dicts only)."""
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_config(cfg, overrides=None):
    """Return ``cfg`` with ``overrides`` deep-merged in (non-mutating)."""
    return deep_merge(cfg, overrides or {})
