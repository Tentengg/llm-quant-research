"""本地数据仓库：Parquet 文件 + DuckDB 查询。"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from quant.config import data_dir


def path(name: str) -> Path:
    return data_dir() / f"{name}.parquet"


def save(df: pd.DataFrame, name: str) -> Path:
    p = path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)  # 原子替换，避免写一半的文件
    return p


def load(name: str) -> pd.DataFrame:
    p = path(name)
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在，先运行数据管道：uv run python -m quant.data.pipeline")
    return pd.read_parquet(p)


def exists(name: str) -> bool:
    return path(name).exists()


def query(sql: str) -> pd.DataFrame:
    """用 DuckDB 直接查 Parquet，表名写成 {name}，例如 SELECT * FROM {prices_stocks}。"""
    import re

    def repl(m):
        return f"read_parquet('{path(m.group(1))}')"

    return duckdb.sql(re.sub(r"\{(\w+)\}", repl, sql)).df()
