"""
constructiq/core/settings.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Centralised, typed settings loader for ConstructIQ.

Reads config/settings.yaml and merges any CONSTRUCTIQ__ prefixed
environment variables (double-underscore delimiter).

Usage
-----
    from constructiq.core.settings import get_settings
    s = get_settings()
    print(s.app.name)
    print(s.database.url)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# ── Project root (two levels up from this file) ─────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"


# ═══════════════════════════════════════════════════════════════════════════
# Section proxy – gives attribute-style access to a nested dict
# ═══════════════════════════════════════════════════════════════════════════

class Section:
    """Lightweight wrapper giving attribute and dict access to a config block."""

    def __init__(self, data: Dict[str, Any]) -> None:
        object.__setattr__(self, "_data", data)

    def __getattr__(self, key: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if key not in data:
            raise AttributeError(f"Config key '{key}' not found in section")
        val = data[key]
        return Section(val) if isinstance(val, dict) else val

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def get(self, key: str, default: Any = None) -> Any:
        data = object.__getattribute__(self, "_data")
        val = data.get(key, default)
        if isinstance(val, dict):
            return Section(val)
        return val

    def as_dict(self) -> Dict[str, Any]:
        return object.__getattribute__(self, "_data")

    def __repr__(self) -> str:
        return f"Section({object.__getattribute__(self, '_data')})"


# ═══════════════════════════════════════════════════════════════════════════
# Settings root
# ═══════════════════════════════════════════════════════════════════════════

class Settings:
    """
    Root settings object.

    Attributes are config file top-level sections returned as Section objects.
    Special properties expose computed/derived values (paths, URLs, etc.).
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self._cfg = cfg

    def __getattr__(self, key: str) -> Any:
        cfg = object.__getattribute__(self, "_cfg")
        if key.startswith("_"):
            raise AttributeError(key)
        if key not in cfg:
            raise AttributeError(f"Config section '{key}' not found")
        val = cfg[key]
        return Section(val) if isinstance(val, dict) else val

    # ── Derived properties ──────────────────────────────────────────────────

    @property
    def secret_key(self) -> str:
        return os.getenv("CONSTRUCTIQ__APP__SECRET_KEY") or self._cfg["app"]["secret_key"]

    @property
    def database_url(self) -> str:
        return os.getenv("CONSTRUCTIQ__DATABASE__URL") or self._cfg["database"]["url"]

    @property
    def base_data_lake(self) -> Path:
        raw = self._cfg["app"]["base_data_lake_path"]
        p = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def log_file(self) -> Path:
        raw = self._cfg["app"]["log_file"]
        p = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def search_index_dir(self) -> Path:
        raw = self._cfg["search"]["index_dir"]
        p = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def ml_model_path(self) -> Path:
        raw = self._cfg["ai"]["ml_model_path"]
        p = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def faiss_index_path(self) -> Path:
        raw = self._cfg["search"]["faiss_index_path"]
        p = Path(raw) if Path(raw).is_absolute() else ROOT / raw
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # ── Classification rule helpers ─────────────────────────────────────────

    @property
    def discipline_rules(self) -> Dict[str, Any]:
        return self._cfg.get("disciplines", {})

    @property
    def project_type_rules(self) -> Dict[str, Any]:
        return self._cfg.get("project_types", {})

    @property
    def category_rules(self) -> Dict[str, Any]:
        return self._cfg.get("document_categories", {})

    @property
    def phase_rules(self) -> Dict[str, Any]:
        return self._cfg.get("phases", {})

    @property
    def role_permissions(self) -> Dict[str, List[str]]:
        return self._cfg.get("permissions", {})


# ═══════════════════════════════════════════════════════════════════════════
# Loader
# ═══════════════════════════════════════════════════════════════════════════

def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _apply_env_overrides(cfg: Dict[str, Any]) -> None:
    """
    Apply CONSTRUCTIQ__SECTION__KEY=value environment overrides in-place.

    Example:
        CONSTRUCTIQ__APP__DEBUG=true  →  cfg["app"]["debug"] = "true"
    """
    prefix = "CONSTRUCTIQ__"
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        parts = env_key[len(prefix):].lower().split("__")
        node = cfg
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
        node[parts[-1]] = env_val


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    cfg = _load_yaml(CONFIG_PATH)
    _apply_env_overrides(cfg)
    return Settings(cfg)
