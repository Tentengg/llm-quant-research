"""策略 D：市场压力识别 + 闪崩对冲。

1. 压力分（0–1）：多个市场压力指标各自换算成"过去两年里的分位数"，再取平均。
   只用市场价格类数据（不会被事后修订），每个指标都只用当天及以前的数据：
   - VIX 期限结构：VIX / VIX3M（大于 1 = 近期恐慌高于远期，典型危机信号）
   - VIX 水平
   - SPY 10 日实际波动
   - SPY 低于 50 日均线的幅度
   - 信用压力：高收益债 / 中期国债 20 日相对表现（HYG/IEF 下跌 = 信用利差走阔）
   - 市场宽度：标普成分股中站上 50 日均线的比例（按当日真实成分计算）
   预留接口：P5 的大模型"世界状态风险分"会作为额外一项加入。
2. 风险缩放系数：给 P6 组合层用，压力越高、所有策略总仓位越低。
3. 波动率管理：见 vol_managed()，按近期波动反向调整仓位。

P3 训练期研究结论（2005–2019）：
- "压力高 + 下跌趋势时做空 SPY"的对冲方案已放弃：危机窗口虽为正，但平时来回止损，
  叠加到 SPY 上夏普从 0.48 降到 0.35–0.38，回撤几乎没改善（高压力期的暴力反弹会轧空空头）。
- 波动率管理（目标 15%、上限 1.5 倍）：SPY 夏普 0.48→0.58，最大回撤 −55%→−33%，换手低。
- 再叠加压力缩放：回撤进一步降到 −28%，夏普不再提升、换手升高，作为可选的回撤控制。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies.common import daily_returns, ewma_vol


def breadth_above_ma(stock_close: pd.DataFrame, member_mask: pd.DataFrame, window: int = 50) -> pd.Series:
    """当日指数成分股中，收盘价高于 window 日均线的比例。"""
    ma = stock_close.rolling(window, min_periods=window).mean()
    valid = member_mask.reindex_like(stock_close).fillna(False).astype(bool) & ma.notna() & stock_close.notna()
    above = (stock_close > ma) & valid
    n = valid.sum(axis=1)
    return (above.sum(axis=1) / n.replace(0, np.nan)).rename("breadth")


def stress_features(etf_close: pd.DataFrame, breadth: pd.Series | None = None) -> pd.DataFrame:
    spy = etf_close["SPY"]
    f = pd.DataFrame(index=etf_close.index)
    if "^VIX" in etf_close and "^VIX3M" in etf_close:
        f["vix_term"] = etf_close["^VIX"] / etf_close["^VIX3M"]
    if "^VIX" in etf_close:
        f["vix_level"] = etf_close["^VIX"]
    f["spy_rvol10"] = spy.pct_change(fill_method=None).rolling(10).std()
    f["spy_below_ma50"] = -(spy / spy.rolling(50).mean() - 1)
    if {"HYG", "IEF"} <= set(etf_close.columns):
        f["credit"] = -np.log(etf_close["HYG"] / etf_close["IEF"]).diff(20)
    if breadth is not None:
        f["breadth"] = -breadth.reindex(etf_close.index)
    return f


def stress_score(features: pd.DataFrame, window: int = 504, min_periods: int = 126) -> pd.Series:
    """每个指标在过去 window 日（含当天）中的分位数，取平均。"""
    pct = features.rolling(window, min_periods=min_periods).rank(pct=True)
    return pct.mean(axis=1, skipna=True).rename("stress")


def risk_scale(stress: pd.Series, start: float = 0.5, end: float = 0.9, floor: float = 0.4) -> pd.Series:
    """压力分 ≤ start 时 1.0，线性降到 end 时的 floor。"""
    s = ((stress - start) / (end - start)).clip(0, 1)
    return (1 - (1 - floor) * s).fillna(1.0).rename("risk_scale")


def vol_managed(close: pd.Series, target_vol: float = 0.15, max_lev: float = 1.5) -> pd.Series:
    """波动率管理仓位：目标波动 / 近期 EWMA 波动，上限 max_lev。"""
    vol = ewma_vol(daily_returns(close.to_frame()))[close.name]
    return (target_vol / vol).clip(upper=max_lev).rename(close.name)

