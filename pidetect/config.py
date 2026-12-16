"""Load configs/default.yaml, then apply the file named in PIDETECT_CONFIG if set."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


@lru_cache(maxsize=1)
def load_config() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    override = os.environ.get("PIDETECT_CONFIG")
    if override:
        _merge(cfg, yaml.safe_load((ROOT / override).read_text(encoding="utf-8")))
    return cfg


def path(kind: str, *parts: str) -> Path:
    """Path under the configured data, models or results directory."""
    return ROOT.joinpath(load_config()["paths"][kind], *parts)
