"""策略 C：跨资产多速度趋势跟踪（危机期收益的主要来源）。

做法（经典 CTA 框架，参数事先固定、只在训练期估计缩放系数）：
1. 每个 ETF 计算两类趋势信号，都换算成"波动率单位"：
   - EWMAC：快慢指数均线之差 / 价格波动，快线 8/16/32/64 日，慢线 = 4 × 快线
   - 风险调整动量：过去 63/126/252 日对数收益 / (日波动 × √天数)
   负责抓 2008、2022 年那种持续数月的熊市；几周内的闪崩由策略 D 负责。
2. 每个信号缩放到训练期平均绝对值 10，截断在 ±20；求平均后再缩放、截断（组合预测值）。
3. 仓位 = 预测值/10 × 资产权重 × 目标波动 / 资产波动 × 分散化乘数。
   资产权重：6 个大类（股指/行业/利率/信用/商品/美元）等权，类内等权。
4. 风险上限：预测组合波动超过 1.5 倍目标就整体缩小；总杠杆不超过 3 倍。
5. 缓冲带调仓：仓位偏离目标不超过标准仓位的 40% 就不交易（训练期换手从 70 倍降到 16 倍）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.strategies.common import (daily_returns, ewma_corr_at, ewma_vol, fit_abs_scalar, group_weights,
                                     predicted_vol, train_end)

GROUPS = {
    "equity_index": ["SPY", "QQQ", "IWM", "EFA", "EEM"],
    "sectors": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
                "SMH", "ITA", "KRE", "XBI"],
    "rates": ["TLT", "IEF", "TIP"],
    "credit": ["LQD", "HYG"],
    "commodities": ["GLD", "SLV", "USO", "DBC"],
    "fx": ["UUP"],
}
UNIVERSE = [t for g in GROUPS.values() for t in g]

# 扩展品种（P4 阶段新增）：更多互不相关的市场是提升趋势策略夏普最可靠的方法，规则与参数不变
GROUPS_EXT = {
    "equity_us": ["SPY", "QQQ", "IWM"],
    "equity_intl": ["EFA", "EEM", "EWJ", "EWG", "EWU", "EWC", "EWA", "EWZ", "FXI", "EWY", "EWT", "EWW", "EWH", "VGK"],
    "sectors": GROUPS["sectors"],
    "rates_us": ["TLT", "IEF", "TIP", "AGG", "MBB"],
    "rates_intl": ["BWX", "EMB"],
    "credit": ["LQD", "HYG"],
    "commodities": ["GLD", "SLV", "USO", "DBC", "UNG", "DBA", "DBB", "DBE", "PPLT", "PALL", "BNO"],
    "fx": ["UUP", "FXE", "FXY", "FXB", "FXA", "FXC", "FXF"],
    "real_estate": ["VNQ", "RWX"],
}


@dataclass
class TrendParams:
    # 训练期对比后选定：去掉最快的 4 日均线和 21 日动量（换手过高、成本吃掉收益），快速反应交给策略 D
    ewmac_fast: tuple = (8, 16, 32, 64)
    tsmom_lookbacks: tuple = (63, 126, 252)
    cap: float = 20.0
    target_vol: float = 0.12
    vol_cap_mult: float = 1.5
    max_gross: float = 3.0
    max_idm: float = 2.5
    buffer_frac: float = 0.4     # 缓冲带 = 该资产"标准仓位"（预测值=10 时的仓位）的 40%，差距超过才交易
    fit_end: str | None = None   # 缩放系数的估计截止日，默认训练期结束


def signal_components(close: pd.DataFrame, p: TrendParams) -> dict[str, pd.DataFrame]:
    """各个原始信号（未缩放）。只用 t 及以前的价格。"""
    r = daily_returns(close)
    dvol = r.ewm(span=36, min_periods=20).std()
    out = {}
    for f in p.ewmac_fast:
        out[f"ewmac_{f}"] = (close.ewm(span=f, min_periods=f).mean()
                             - close.ewm(span=4 * f, min_periods=4 * f).mean()) / (close * dvol)
    for n in p.tsmom_lookbacks:
        out[f"mom_{n}"] = np.log(close / close.shift(n)) / (dvol * np.sqrt(n))
    return out


def combined_forecast(close: pd.DataFrame, p: TrendParams) -> tuple[pd.DataFrame, dict]:
    fit_end = pd.Timestamp(p.fit_end) if p.fit_end else train_end()
    comps = signal_components(close, p)
    scaled, info = [], {}
    for k, raw in comps.items():
        s = fit_abs_scalar(raw, fit_end)
        info[k] = s
        scaled.append((raw * s).clip(-p.cap, p.cap))
    avg = sum(x.fillna(0) for x in scaled) / sum(x.notna().astype(float) for x in scaled).replace(0, np.nan)
    fdm = fit_abs_scalar(avg, fit_end)
    info["fdm"] = fdm
    return (avg * fdm).clip(-p.cap, p.cap), info


def target_weights(close: pd.DataFrame, p: TrendParams | None = None,
                   groups: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict]:
    p = p or TrendParams()
    groups = groups or GROUPS
    fit_end = pd.Timestamp(p.fit_end) if p.fit_end else train_end()
    universe = [t for g in groups.values() for t in g]
    close = close[[c for c in universe if c in close.columns]]
    r = daily_returns(close)
    fc, info = combined_forecast(close, p)
    vol = ewma_vol(r)
    avail = (close.notna() & fc.notna() & vol.notna()).astype(float)
    iw = group_weights(avail, groups)

    # 分散化乘数：用训练期各资产"单独交易"的收益相关性估计
    sub = ((fc / 10) * p.target_vol / vol).shift(1) * r
    c = sub.loc[:fit_end].corr().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(c, 1.0)
    w_avg = iw.loc[:fit_end].mean()
    w_avg = (w_avg / w_avg.sum()).to_numpy()
    idm = float(min(p.max_idm, 1 / np.sqrt(max(w_avg @ c @ w_avg, 1e-6))))
    info["idm"] = idm

    w = ((fc / 10) * iw * p.target_vol / vol * idm).fillna(0.0)

    # 风险上限：逐日预测组合波动，超过 vol_cap_mult × 目标就整体缩小；总杠杆不超过 max_gross
    corr = ewma_corr_at(r)
    scale = _risk_cap_scale(w, vol, corr, p)
    w = w.mul(scale, axis=0)
    unit = (iw * p.target_vol / vol * idm).mul(scale, axis=0).fillna(0.0)
    w = apply_buffer(w, unit * p.buffer_frac)
    # 缓冲后的持仓可能比目标多出一个缓冲宽度：再检查一次上限，保证风控承诺始终成立
    w = w.mul(_risk_cap_scale(w, vol, corr, p), axis=0)
    nz = w.index[w.abs().sum(axis=1) > 0]
    w = w.loc[nz[0]:]  # 保留全零行：信号全部归零时要能平仓
    return w, info


def _risk_cap_scale(w: pd.DataFrame, vol: pd.DataFrame, corr: pd.DataFrame, p: TrendParams) -> pd.Series:
    """逐日缩放系数（≤1）：预测波动不超过 vol_cap_mult × 目标，总杠杆不超过 max_gross。
    相关矩阵还没有（新上市不足 60 天）的日子只做杠杆上限。"""
    corr_dates = set(corr.index.get_level_values(0).unique())
    cap = p.vol_cap_mult * p.target_vol
    scale = pd.Series(1.0, index=w.index)
    for d in w.index[w.abs().sum(axis=1) > 0]:
        s = 1.0
        if d in corr_dates:
            pv = predicted_vol(w.loc[d], vol.loc[d], corr.loc[d])
            if pv > cap:
                s = cap / pv
        g = w.loc[d].abs().sum() * s
        if g > p.max_gross:
            s *= p.max_gross / g
        scale[d] = s
    return scale


def apply_buffer(target: pd.DataFrame, buffer: pd.DataFrame) -> pd.DataFrame:
    """缓冲带调仓：持仓落在 [目标-缓冲, 目标+缓冲] 内就不动，否则只调到缓冲带边缘。
    只依赖逐日目标值本身（路径依赖但不看未来），大幅降低因信号小幅波动导致的换手。"""
    T, B = target.to_numpy(), np.nan_to_num(buffer.to_numpy())
    held = np.zeros(T.shape[1])
    out = np.zeros_like(T)
    for i in range(len(T)):
        lo, hi = T[i] - B[i], T[i] + B[i]
        held = np.clip(held, lo, hi)
        held = np.where(T[i] == 0, 0.0, held)  # 目标为 0（信号消失/未上市）直接平仓
        out[i] = held
    return pd.DataFrame(out, index=target.index, columns=target.columns)

