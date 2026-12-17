"""实盘日志/报告目录（可用环境变量 LOG_DIR / REPORT_DIR 覆盖，方便容器挂载）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from quant.config import ROOT


def _dir(env_name: str, default: Path, sub: str) -> Path:
    base = Path(os.getenv(env_name, default))
    if not base.is_absolute():
        base = ROOT / base
    p = base / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def live_log_dir() -> Path:
    return _dir("LOG_DIR", ROOT / "logs", "live")


def report_dir() -> Path:
    return _dir("REPORT_DIR", ROOT / "reports", "live")


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path
