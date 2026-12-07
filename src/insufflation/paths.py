"""Where the data lives.

The data never leaves the chair's cluster. Each machine says where it is in
``configs/paths.yaml`` (copy ``configs/paths.example.yaml``) or with the
``INSUFFLATION_DATA_ROOT`` environment variable, which wins if both are set.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def _load_paths_config() -> dict:
    cfg = CONFIG_DIR / "paths.yaml"
    if not cfg.exists():
        return {}
    return yaml.safe_load(cfg.read_text()) or {}


def data_root() -> Path:
    """Root of the dataset: one ``<case>/`` folder per case (see ``data/README.md``)."""
    env = os.environ.get("INSUFFLATION_DATA_ROOT")
    if env:
        return Path(env)
    cfg = _load_paths_config()
    if "data_root" in cfg:
        return Path(cfg["data_root"]).expanduser()
    return REPO_ROOT / "data"


def output_root() -> Path:
    """Where runs write their results (``outputs/`` unless configured)."""
    cfg = _load_paths_config()
    return Path(cfg.get("output_root", REPO_ROOT / "outputs")).expanduser()
