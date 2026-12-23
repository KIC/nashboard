"""Differentiable Kalman-Net research package."""

from __future__ import annotations

from pathlib import Path
import yaml

RESEARCH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = RESEARCH_DIR / "config.yaml"
CACHE_DIR = RESEARCH_DIR / "cache"
RESULTS_DIR = RESEARCH_DIR / "results"
FIGURES_DIR = RESEARCH_DIR / "figures"


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
