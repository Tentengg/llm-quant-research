"""P6 组合层：把多个策略（子组合）按风险预算合成一份目标仓位。

步骤（所有缩放系数都只用前一日及以前的数据，不看未来）：
1. 每个子策略先单独回测，得到日收益序列。
2. 子策略缩放系数 k_i(t) = 预算_i × 目标波动 / 子策略过去的 EWMA 波动（风险平价的简化版）。
3. 合并仓位 W(t) = Σ k_i(t) × w_i(t)（不同策略持有同一标的时自动轧差，节省成本）。
4. 组合层波动目标：用"按 k_i 合成的模拟收益"的过去波动，再整体缩放到目标波动；总杠杆不超过上限。
5. 合并后的仓位整体再回测一次，得到真实的扣费收益。
可选：乘以压力缩放系数（regime.risk_scale），压力越高总仓位越低。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant.backtest.engine import BacktestResult, CostModel, run_backtest

ANN = np.sqrt(252)


@dataclass
class CombineParams:
    budgets: dict = field(default_factory=dict)   # 子策略名 → 风险预算（自动归一）
    target_vol: float = 0.12
    vol_span: int = 63
    max_sleeve_scale: float = 3.0
    max_port_scale: float = 2.0
    max_gross: float = 3.0
    rebalance_threshold: float = 0.002
    scale_every: int = 5          # 缩放系数每 5 个交易日更新一次（每周），避免每天随波动微调带来的成本


def daily_weights(w: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """把只在调仓日有行的仓位表铺到每个交易日（调仓日之间持有不变）。"""
    w = w.sort_index()
    return w.reindex(cal.union(w.index)).ffill().reindex(cal).fillna(0.0)


def ewma_ann_vol(r: pd.Series | pd.DataFrame, span: int) -> pd.Series | pd.DataFrame:
    return r.ewm(span=span, min_periods=max(20, span // 3)).std() * ANN


def combine(sleeve_w: dict[str, pd.DataFrame], sleeve_r: dict[str, pd.Series], cal: pd.DatetimeIndex,
            p: CombineParams, risk_scale: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(sleeve_w)
    b = pd.Series({k: p.budgets.get(k, 1.0) for k in names}, dtype=float)
    b = b / b.sum()
    R = pd.DataFrame({k: sleeve_r[k].reindex(cal) for k in names})
    vol = ewma_ann_vol(R, p.vol_span).shift(1)                       # 只用到前一日
    K = (b * p.target_vol / vol).clip(upper=p.max_sleeve_scale)
    K = K.where(vol.notna(), 0.0)
    if p.scale_every > 1:  # 只在更新日取值，之间保持不变（仍只用过去的数据）
        keep = np.arange(len(K)) % p.scale_every == 0
        K = K.where(pd.Series(keep, index=K.index), np.nan).ffill().fillna(0.0)
    proxy = (K.shift(0) * R.fillna(0)).sum(axis=1)                  # 第 t 日收益用第 t 日（前一日已知）的系数
    pvol = ewma_ann_vol(proxy, p.vol_span).shift(1)
    s = (p.target_vol / pvol).clip(upper=p.max_port_scale).fillna(1.0)
    if p.scale_every > 1:
        keep = np.arange(len(s)) % p.scale_every == 0
        s = s.where(keep).ffill().fillna(1.0)
    if risk_scale is not None:
        s = s * risk_scale.reindex(cal).fillna(1.0)
    cols = sorted(set().union(*[w.columns for w in sleeve_w.values()]))
    W = pd.DataFrame(0.0, index=cal, columns=cols)
    for k in names:
        W = W.add(daily_weights(sleeve_w[k], cal).reindex(columns=cols, fill_value=0.0).mul(K[k] * s, axis=0),
                  fill_value=0.0)
    g = W.abs().sum(axis=1)
    W = W.mul((p.max_gross / g).clip(upper=1.0).fillna(1.0), axis=0)
    scales = K.mul(s, axis=0)
    # 只保留目标真正变化的日子：其余日子不输出行，让仓位随价格自然漂移，避免每天"拉回目标"的无谓交易
    changed = W.diff().abs().sum(axis=1) > 1e-9
    changed.iloc[0] = True
    return W[changed], scales


def run_sleeves(sleeve_w: dict[str, pd.DataFrame], open_px, close_px, rf, start, end,
                costs: CostModel | None = None) -> dict[str, BacktestResult]:
    out = {}
    for k, w in sleeve_w.items():
        out[k] = run_backtest(w, open_px, close_px, rf_annual_pct=rf, costs=costs or CostModel.from_settings(),
                              start=start, end=end)
    return out
