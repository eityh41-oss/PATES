"""Configuration loading and override helpers.

A PATES road configuration contains top-level ``energy``, ``numerics``,
``fd_default`` and ``observables`` blocks plus a ``scenarios`` mapping. The
loader accepts YAML and JSON.
"""

import copy
import json

import yaml


def load_config(path):
    """Load a config from a ``.yaml``/``.yml`` or ``.json`` file into a dict."""
    with open(path, encoding="utf-8") as f:
        if str(path).endswith(".json"):
            return json.load(f)
        return yaml.safe_load(f)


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
