"""策略共用工具：波动率估计、预测值缩放、研究期保护。

研究纪律：开发阶段只看训练期（≤2019）和验证期（2020–2022）。
测试期（2023-01 起）在 P7 之前不允许被任何研究脚本触碰，见 research_end()。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.config import settings

ANN = np.sqrt(252)


def train_end() -> pd.Timestamp:
    return pd.Timestamp(settings()["dates"]["train"][1])


def research_end() -> pd.Timestamp:
    """开发阶段允许看到的最后一天（验证期结束）。"""
    return pd.Timestamp(settings()["dates"]["valid"][1])


def guard_period(end) -> pd.Timestamp:
    e = pd.Timestamp(end)
    if e > research_end():
        raise PermissionError(f"研究阶段禁止使用 {research_end().date()} 之后的数据（测试集要留到 P7）")
    return e


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change(fill_method=None)


def ewma_vol(returns: pd.DataFrame, span: int = 36, floor: float = 0.04) -> pd.DataFrame:
    """年化 EWMA 波动率；短期估计和长期（约 1 年）均值混合，避免过度反应，并设下限。"""
    short = returns.ewm(span=span, min_periods=20).std() * ANN
    long = returns.ewm(span=252, min_periods=60).std() * ANN
    vol = 0.7 * short + 0.3 * long.fillna(short)
    return vol.clip(lower=floor)


def fit_abs_scalar(raw: pd.DataFrame, fit_end, target: float = 10.0) -> float:
    """把预测值缩放到训练期平均绝对值 = target（只用训练期数据估计）。"""
    v = raw.loc[:fit_end].abs().stack()
    m = float(v.mean()) if len(v) else np.nan
    return target / m if m and np.isfinite(m) and m > 0 else 1.0


def group_weights(available: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """组间等权、组内等权；某天尚未上市的 ETF 不分配权重，组内其余重新分摊。"""
    out = pd.DataFrame(0.0, index=available.index, columns=available.columns)
    active_groups = []
    for g, members in groups.items():
        mem = [m for m in members if m in available.columns]
        if not mem:
            continue
        cnt = available[mem].sum(axis=1)
        for m in mem:
            out[m] = np.where(cnt > 0, available[m] / cnt.replace(0, np.nan), 0.0)
        active_groups.append((cnt > 0).astype(float))
    n_groups = pd.concat(active_groups, axis=1).sum(axis=1).replace(0, np.nan)
    return out.div(n_groups, axis=0).fillna(0.0)


def ewma_corr_at(returns: pd.DataFrame, span: int = 250) -> pd.DataFrame:
    """逐日 EWMA 相关系数矩阵（MultiIndex：date, asset）。"""
    return returns.ewm(span=span, min_periods=60).corr()


def predicted_vol(w: pd.Series, vol: pd.Series, corr: pd.DataFrame, shrink: float = 0.0) -> float:
    """用 波动率 × 相关系数 估算组合年化波动（shrink>0 时向单位阵收缩，会低估相关资产的风险，默认不收缩）。"""
    cols = w.index[(w != 0) & vol.notna()]
    if len(cols) == 0:
        return 0.0
    c = corr.reindex(index=cols, columns=cols).fillna(0.0).to_numpy()
    np.fill_diagonal(c, 1.0)
    c = (1 - shrink) * c + shrink * np.eye(len(cols))
    x = (w[cols] * vol[cols]).to_numpy()
    return float(np.sqrt(max(x @ c @ x, 0.0)))
