"""读取 config/settings.yaml 与 .env。所有模块都从这里拿配置。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir() -> Path:
    p = Path(os.getenv("DATA_DIR", ROOT / "data"))
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def env(name: str, default: str | None = None) -> str | None:
    return os.getenv(name, default)


def all_etfs() -> list[str]:
    e = settings()["etfs"]
    out: list[str] = []
    for k, v in e.items():
        out += v
    return list(dict.fromkeys(out))
