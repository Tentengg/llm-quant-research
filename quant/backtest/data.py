"""给回测准备宽表数据：开盘价、收盘价（复权）、成交额、无风险利率、基准。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from quant.data import storage


@dataclass
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    close_raw: pd.DataFrame
    dollar_volume: pd.DataFrame
    rf_annual_pct: pd.Series          # 年化 %，联邦基金有效利率（按发布滞后对齐）

    @property
    def rf_daily(self) -> pd.Series:
        return (1 + self.rf_annual_pct / 100) ** (1 / 252) - 1

    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)


@lru_cache(maxsize=4)
def _load(kind: str) -> pd.DataFrame:
    return storage.load({"etf": "prices_etfs", "stock": "prices_stocks"}[kind])


def load_panel(tickers: list[str] | None = None, kind: str = "etf") -> Panel:
    df = _load(kind)
    if tickers is not None:
        df = df[df["ticker"].isin(tickers)]
    piv = lambda f: df.pivot(index="date", columns="ticker", values=f).sort_index()
    close = piv("close")
    spy = _load("etf")
    cal = pd.DatetimeIndex(sorted(spy.loc[spy["ticker"] == "SPY", "date"].unique()))
    cal = cal[(cal >= close.index.min()) & (cal <= close.index.max())]
    macro = storage.load("macro_pit").set_index("date")
    rf = macro["DFF"].reindex(cal).ffill()
    return Panel(open=piv("open").reindex(cal), close=close.reindex(cal), close_raw=piv("close_raw").reindex(cal),
                 dollar_volume=piv("dollar_volume").reindex(cal), rf_annual_pct=rf)


def benchmark_returns(ticker: str = "SPY") -> pd.Series:
    e = _load("etf")
    s = e[e["ticker"] == ticker].set_index("date")["close"].sort_index()
    return s.pct_change().rename(ticker)
