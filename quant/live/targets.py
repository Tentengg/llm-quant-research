"""可插拔的目标权重函数：strategy 名称 → fn(ctx) -> {ticker: NAV 占比（负 = 做空）}。

真实策略（P6 组合层输出）接入时，在 STRATEGIES 里注册一个函数即可，runner/风控/下单代码不用改。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from quant.config import settings

from quant.execution.broker import Broker
from quant.execution.models import AccountSnapshot, ClockInfo, PositionInfo


@dataclass
class TargetContext:
    broker: Broker
    clock: ClockInfo
    account: AccountSnapshot
    positions: dict[str, PositionInfo]
    info: dict = field(default_factory=dict)   # 目标函数可以写入诊断信息，会进运行日志


def _local_close(ticker: str, adjusted: bool = True) -> pd.Series:
    from quant.data import storage
    df = storage.load("prices_etfs")
    s = df[df["ticker"] == ticker].set_index("date")["close" if adjusted else "close_raw"].sort_index()
    return s.rename(ticker)


# ------------------------------------------------------------------------------------------------ DEMO
DEMO_BASE = {"SPY": 0.50, "IEF": 0.30, "GLD": 0.20}


def demo_targets(ctx: TargetContext) -> dict[str, float]:
    """【DEMO，不是正式策略】50% SPY / 30% IEF / 20% GLD × SPY 波动率管理系数（上限 1.0，不加杠杆）。

    只用于打通实盘链路。注意：风控的单只 ETF 上限（risk.max_single_etf=15%）会把它裁剪成 15/15/15。
    """
    from quant.strategies.regime import vol_managed
    spy = _local_close("SPY").dropna()
    scale = float(vol_managed(spy, target_vol=0.15, max_lev=1.5).iloc[-1])
    scale = min(scale, 1.0)
    ctx.info.update({"demo": True, "vol_scale_raw_capped": round(scale, 4), "as_of_data": str(spy.index[-1].date())})
    return {k: v * scale for k, v in DEMO_BASE.items()}


def flat_targets(ctx: TargetContext) -> dict[str, float]:
    """全部空仓（测试/演示用）。"""
    return {}


def core_hedge_targets(ctx: TargetContext) -> dict[str, float]:
    """模拟盘前向检验组合 core_hedge v1（quant/portfolio/core_hedge.py）：用本地 ETF 收盘价的最新一行。"""
    from quant.backtest.data import load_panel
    from quant.portfolio import core_hedge
    close = load_panel(None, kind="etf").close
    sleeve = float((settings().get("live", {}) or {}).get("crypto_sleeve", 0.0) or 0.0)
    w = core_hedge.weights(close).iloc[-1] * (1.0 - sleeve)   # 剩余资金给加密趋势仓位（quant.live.crypto）
    w = w[w.abs() > 1e-4]
    ctx.info.update({"strategy": "core_hedge v1", "crypto_sleeve": sleeve, "as_of_data": str(close.index[-1].date()),
                     "gross": round(float(w.abs().sum()), 4), "net": round(float(w.sum()), 4)})
    return {k: float(v) for k, v in w.items()}


STRATEGIES: dict[str, Callable[[TargetContext], dict[str, float]]] = {
    "demo": demo_targets,
    "flat": flat_targets,
    "core_hedge": core_hedge_targets,
}


def register(name: str, fn: Callable[[TargetContext], dict[str, float]]) -> None:
    STRATEGIES[name] = fn
