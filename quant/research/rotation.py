"""研究方向 rotation：行业 / 跨资产 ETF 的横截面轮动（和策略 C 的时间序列趋势互补）。

所有函数只用第 t 天收盘及以前的价格计算第 t 天的目标仓位（截断测试见 tests/test_research_rotation.py）。
调仓日 = 每月（或每周）第一个交易日，只看前一行的日期判断，不需要知道下一个交易日。

两类组合：
1. mn_weights：市场中性多空。按打分排序，做多前 N、做空后 N；腿内按 1/波动 加权；
   两腿按滚动 252 日 Beta 配平（Beta 中性）；整体按滚动 126 日协方差缩放到目标波动，杠杆上限 max_gross。
   打分可选：12-1 动量、6 月动量、13612W 加权动量、风险调整动量、短期反转、低 Beta（BAB）。
2. daa_weights / gem_weights：只做多的跨资产相对 + 绝对动量（Keller-Keuning DAA 的金丝雀机制、Antonacci GEM）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ANN = np.sqrt(252)

SECTORS_CORE = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
SECTORS_EXT = SECTORS_CORE + ["SMH", "ITA", "KRE", "XBI"]
# DAA-G12 的可得替代：VGK/EWJ→EFA，VWO→EEM，GSG→DBC，无 VNQ
DAA_RISKY = ["SPY", "IWM", "QQQ", "EFA", "EEM", "GLD", "DBC", "TLT", "HYG", "LQD"]
DAA_CASH = ["SHY", "IEF", "LQD"]
DAA_CANARY = ["EEM", "IEF"]   # 原文 VWO + BND；数据里没有 BND，用 IEF 代替
UNIVERSES = {"core": SECTORS_CORE, "ext": SECTORS_EXT}


# ---------------------------------------------------------------- 基础工具
def rebalance_mask(index: pd.DatetimeIndex, freq: str = "M") -> pd.Series:
    """每月（M）/每周（W）第一个交易日为 True。只比较当前行与上一行，截断数据不会改变结果。"""
    if freq == "M":
        key = pd.Series(index.year * 100 + index.month, index=index)
    elif freq == "W":
        iso = index.isocalendar()
        key = pd.Series(iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=index)
    else:
        raise ValueError(freq)
    return key.ne(key.shift(1))


def ret_over(close: pd.DataFrame, n: int, skip: int = 0) -> pd.DataFrame:
    """t-n 到 t-skip 的收益。"""
    return close.shift(skip) / close.shift(n) - 1


def w13612(close: pd.DataFrame) -> pd.DataFrame:
    """DAA 的 13612W 动量：(12·r1 + 4·r3 + 2·r6 + r12)/4，近期权重大。"""
    return (12 * ret_over(close, 21) + 4 * ret_over(close, 63) + 2 * ret_over(close, 126)
            + ret_over(close, 252)) / 4


def score(close: pd.DataFrame, kind: str, bench: pd.Series | None = None) -> pd.DataFrame:
    r = close.pct_change(fill_method=None)
    vol = r.rolling(126, min_periods=100).std() * ANN
    if kind == "m12_1":
        return ret_over(close, 252, 21)
    if kind == "m6":
        return ret_over(close, 126)
    if kind == "w13612":
        return w13612(close)
    if kind == "ra12_1":
        return ret_over(close, 252, 21) / vol
    if kind == "rev5":
        return -ret_over(close, 5)
    if kind == "rev21":
        return -ret_over(close, 21)
    if kind == "lowbeta":
        return -rolling_beta(r, bench.pct_change(fill_method=None))
    raise ValueError(kind)


def rolling_beta(r: pd.DataFrame, rb: pd.Series, n: int = 252) -> pd.DataFrame:
    rb = rb.reindex(r.index)
    cov = r.rolling(n, min_periods=200).cov(rb)
    var = rb.rolling(n, min_periods=200).var()
    return cov.div(var, axis=0)


# ---------------------------------------------------------------- 市场中性多空
@dataclass
class MNParams:
    score: str = "m12_1"
    universe: str = "core"
    n: int = 3
    freq: str = "M"
    target_vol: float = 0.10
    max_gross: float = 4.0
    beta_clip: tuple = (0.3, 2.0)
    cov_window: int = 126


def mn_weights(close: pd.DataFrame, p: MNParams, bench_col: str = "SPY") -> pd.DataFrame:
    """返回只含调仓日的目标权重表（列 = 该方向的 ETF）。"""
    cols = [c for c in UNIVERSES[p.universe] if c in close.columns]
    px = close[cols]
    r = px.pct_change(fill_method=None)
    sc = score(px, p.score, close[bench_col])
    vol = r.rolling(63, min_periods=50).std() * ANN
    beta = rolling_beta(r, close[bench_col].pct_change(fill_method=None)).clip(*p.beta_clip)
    reb = rebalance_mask(close.index, p.freq)
    rows = {}
    for d in close.index[reb.to_numpy()]:
        s = sc.loc[d]
        ok = s.notna() & vol.loc[d].notna() & beta.loc[d].notna() & px.loc[d].notna()
        s = s[ok]
        w = pd.Series(0.0, index=cols)
        if len(s) >= 2 * p.n:
            rk = s.sort_values(kind="mergesort")
            lo, hi = list(rk.index[:p.n]), list(rk.index[-p.n:])
            iv = 1 / vol.loc[d]
            wl, ws = iv[hi] / iv[hi].sum(), iv[lo] / iv[lo].sum()
            bl, bs = float((wl * beta.loc[d, hi]).sum()), float((ws * beta.loc[d, lo]).sum())
            a, b = 2 * bs / (bl + bs), 2 * bl / (bl + bs)   # a·βL = b·βS，总杠杆 2
            w[hi], w[lo] = a * wl, -b * ws
            sel = hi + lo
            cov = r[sel].loc[:d].tail(p.cov_window).cov().to_numpy() * 252
            x = w[sel].to_numpy()
            pv = float(np.sqrt(max(x @ cov @ x, 1e-12)))
            k = min(p.target_vol / pv, p.max_gross / w.abs().sum())
            w = w * k
        rows[d] = w
    return pd.DataFrame(rows).T.reindex(columns=cols).fillna(0.0)


# ---------------------------------------------------------------- 只做多跨资产轮动
@dataclass
class DAAParams:
    top: int = 6
    canary: bool = True          # False：不用金丝雀，改为逐个资产的绝对动量过滤（动量 ≤0 的仓位换成最佳现金资产）
    breadth: int = 2             # B：坏金丝雀个数 ≥ B 时全部转入现金资产


def daa_weights(close: pd.DataFrame, p: DAAParams) -> pd.DataFrame:
    risky = [c for c in DAA_RISKY if c in close.columns]
    cash = [c for c in DAA_CASH if c in close.columns]
    cols = sorted(set(risky + cash))
    mom = w13612(close[cols])
    reb = rebalance_mask(close.index, "M")
    rows = {}
    for d in close.index[reb.to_numpy()]:
        m = mom.loc[d]
        w = pd.Series(0.0, index=cols)
        mr, mc = m[risky].dropna(), m[cash].dropna()
        if len(mr) >= p.top and len(mc):
            best_cash = mc.idxmax()
            top = list(mr.sort_values(ascending=False, kind="mergesort").index[:p.top])
            if p.canary:
                bad = int((m[DAA_CANARY] <= 0).sum())
                cf = min(1.0, bad / p.breadth)
                for t in top:
                    w[t] += (1 - cf) / p.top
                w[best_cash] += cf
            else:
                for t in top:
                    w[t if m[t] > 0 else best_cash] += 1 / p.top
        rows[d] = w
    return pd.DataFrame(rows).T.reindex(columns=cols).fillna(0.0)


def gem_weights(close: pd.DataFrame) -> pd.DataFrame:
    """Antonacci 全球股票动量：SPY 12 月收益 > SHY 则持有 SPY/EFA 中较强者，否则持有 IEF。"""
    cols = ["SPY", "EFA", "IEF", "SHY"]
    m = ret_over(close[cols], 252)
    reb = rebalance_mask(close.index, "M")
    rows = {}
    for d in close.index[reb.to_numpy()]:
        w = pd.Series(0.0, index=cols)
        x = m.loc[d]
        if x.notna().all():
            if x["SPY"] > x["SHY"]:
                w["SPY" if x["SPY"] >= x["EFA"] else "EFA"] = 1.0
            else:
                w["IEF"] = 1.0
        rows[d] = w
    return pd.DataFrame(rows).T.reindex(columns=cols).fillna(0.0)


# ---------------------------------------------------------------- 配置表（事先登记的全部候选）
def config_grid() -> dict[str, tuple[str, object]]:
    g: dict[str, tuple[str, object]] = {}
    for u in ("core", "ext"):
        for s in ("m12_1", "m6", "w13612", "ra12_1"):
            g[f"MN-{s}-{u}"] = ("mn", MNParams(score=s, universe=u))
        g[f"MN-rev5W-{u}"] = ("mn", MNParams(score="rev5", universe=u, freq="W"))
        g[f"MN-rev21-{u}"] = ("mn", MNParams(score="rev21", universe=u))
        g[f"MN-lowbeta-{u}"] = ("mn", MNParams(score="lowbeta", universe=u))
    g["DAA-T6-canary"] = ("daa", DAAParams(top=6, canary=True))
    g["DAA-T3-canary"] = ("daa", DAAParams(top=3, canary=True))
    g["DM-T6-absfilter"] = ("daa", DAAParams(top=6, canary=False))
    g["GEM"] = ("gem", None)
    return g


def build(close: pd.DataFrame, kind: str, params) -> pd.DataFrame:
    if kind == "mn":
        return mn_weights(close, params)
    if kind == "daa":
        return daa_weights(close, params)
    if kind == "gem":
        return gem_weights(close)
    raise ValueError(kind)
