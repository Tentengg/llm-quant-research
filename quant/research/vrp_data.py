"""VRP 方向：下载波动率 ETP 行情，存到自己的文件 prices_extra_vrp（只保留 ≤ research_end 的数据）。

    uv run python -m quant.research.vrp_data
"""
from __future__ import annotations

import pandas as pd

from quant.data import storage
from quant.data.prices import download
from quant.strategies.common import research_end

NAME = "prices_extra_vrp"
TICKERS = ["SVXY", "VIXY", "VXX", "UVXY", "SVOL", "VXZ", "ZIV", "VIXM"]


def build() -> pd.DataFrame:
    df, missing = download(TICKERS, "2010-01-01", chunk=1, pause=1.0)
    print("缺失：", missing)
    df = df[df["date"] <= research_end()].reset_index(drop=True)  # 测试期数据不落盘
    storage.save(df, NAME)
    return df


def load_extra() -> pd.DataFrame:
    df = storage.load(NAME)
    return df[df["date"] <= research_end()]


if __name__ == "__main__":
    d = build()
    print(d.groupby("ticker")["date"].agg(["min", "max", "count"]))
