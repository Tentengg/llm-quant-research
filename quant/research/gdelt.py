"""GDELT 新闻"危机关注度"作为压力分的提前预警输入（方向名 gdelt）：特征 + 增强压力分。

时间对齐（因果性）：GDELT 时间线按 UTC 自然日给点。第 t 个美股交易日（收盘 20:00/21:00 UTC）
只使用 UTC 日期 ≤ t−1 的新闻（即截至 t 日 00:00 UTC，比收盘早 ~20 小时）。所有窗口都是向后看的。

特征（先在自然日序列上计算，周末新闻也计入，再映射到交易日）：
- 每个主题的关注度 share_k = 匹配文章数 / 当日 GDELT 监控文章总数；取 log。
- surge_k：近 7 天均值相对"再往前 90 天"基线（第 d−97..d−7 天）的 z 分数。
- gd_surge  = 各主题 surge_k 的平均（总体危机关注度飙升）
- gd_breadth = surge_k > 1 的主题占比（几类危机同时升温）
- gd_tone   = −(近 7 天平均情绪 − 基线 90 天平均情绪)，情绪按文章数加权跨主题平均；越大 = 越负面

增强压力分：regime.stress_features 的价格类指标 + GDELT 特征，用与 regime.stress_score 完全相同的方法
（每个指标在过去 504 个交易日中的分位数，最少 126 天，取平均）。GDELT 特征缺失时自动退化为纯价格压力分。
不修改 regime.py，也不覆盖 data/stress_score.parquet。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.strategies import regime

SURGE_SHORT = 7
BASE_LEN = 90
BASE_MIN = 60
EPS = 1e-6


@dataclass(frozen=True)
class GdeltConfig:
    name: str
    features: tuple = ("gd_surge", "gd_breadth", "gd_tone")


# 事先登记的配置（全部计入配置数）
CONFIGS = {
    "A3": GdeltConfig("A3", ("gd_surge", "gd_breadth", "gd_tone")),   # 主配置
    "B1": GdeltConfig("B1", ("gd_surge",)),                            # 次配置：只加一个综合关注度
}
PRIMARY = "A3"
WARN_LEVEL = 0.65


def _wide(daily: pd.DataFrame, col: str) -> pd.DataFrame:
    w = daily.pivot(index="date", columns="topic", values=col).sort_index()
    full = pd.date_range(w.index.min(), w.index.max(), freq="D")
    return w.reindex(full)


def _surge(x: pd.DataFrame) -> pd.DataFrame:
    short = x.rolling(SURGE_SHORT, min_periods=5).mean()
    base = x.shift(SURGE_SHORT)
    mu = base.rolling(BASE_LEN, min_periods=BASE_MIN).mean()
    sd = base.rolling(BASE_LEN, min_periods=BASE_MIN).std()
    return (short - mu) / sd.where(sd > 0)


def calendar_features(daily: pd.DataFrame) -> pd.DataFrame:
    """UTC 自然日上的 GDELT 特征（第 d 行只用 ≤ d 的数据）。"""
    cnt = _wide(daily, "count")
    norm = _wide(daily, "norm").max(axis=1)              # 各主题的 norm 是同一个"当日总文章数"
    tone = _wide(daily, "tone")
    share = np.log(cnt.div(norm.where(norm > 0), axis=0) + EPS)
    sk = _surge(share)
    out = pd.DataFrame(index=cnt.index)
    out["gd_surge"] = sk.mean(axis=1, skipna=True)
    out["gd_breadth"] = (sk > 1).astype(float).where(sk.notna()).mean(axis=1, skipna=True)
    wt = cnt.where(tone.notna())
    tone_all = (tone * wt).sum(axis=1, min_count=1) / wt.sum(axis=1, min_count=1)
    t_short = tone_all.rolling(SURGE_SHORT, min_periods=5).mean()
    t_base = tone_all.shift(SURGE_SHORT).rolling(BASE_LEN, min_periods=BASE_MIN).mean()
    out["gd_tone"] = -(t_short - t_base)
    for k in sk.columns:
        out[f"surge_{k}"] = sk[k]
    return out


def to_trading_days(cal_feat: pd.DataFrame, trading_index: pd.DatetimeIndex) -> pd.DataFrame:
    """交易日 t 取 UTC 日期 ≤ t−1 的最新特征（滞后一个自然日，避免用到收盘后的新闻）。"""
    lagged = cal_feat.copy()
    lagged.index = lagged.index + pd.Timedelta(days=1)
    return lagged.reindex(trading_index, method="ffill", limit=4)


def gdelt_features(daily: pd.DataFrame, trading_index: pd.DatetimeIndex) -> pd.DataFrame:
    return to_trading_days(calendar_features(daily), trading_index)


def price_features(etf_close: pd.DataFrame, breadth: pd.Series | None) -> pd.DataFrame:
    return regime.stress_features(etf_close, breadth)


def augmented_stress(price_feat: pd.DataFrame, gd_feat: pd.DataFrame, cfg: GdeltConfig) -> pd.Series:
    f = pd.concat([price_feat, gd_feat.reindex(price_feat.index)[list(cfg.features)]], axis=1)
    return regime.stress_score(f).rename(f"stress_{cfg.name}")


def gdelt_only_score(gd_feat: pd.DataFrame, cfg: GdeltConfig) -> pd.Series:
    """诊断用：只用 GDELT 特征的分位数平均。"""
    return regime.stress_score(gd_feat[list(cfg.features)]).rename("stress_gdelt_only")


# ---------------------------------------------------------------- 预警评估
# 事先按 SPY 收盘价定义的回撤区间（高点, 低点）
EPISODES = {
    "2018-02 波动率崩盘": ("2018-01-26", "2018-02-08"),
    "2018 Q4": ("2018-09-20", "2018-12-24"),
    "2019-05 关税": ("2019-04-30", "2019-06-03"),
    "2019-08 关税/倒挂": ("2019-07-26", "2019-08-05"),
}
EPISODES_VALID = {
    "2020-02 闪崩": ("2020-02-19", "2020-03-23"),
}


def first_cross(stress: pd.Series, peak, trough, level: float = WARN_LEVEL, lookback: int = 20):
    """区间 [高点前 lookback 个交易日, 低点] 内压力分首次 ≥ level 的日期；之前若已在 level 之上，取窗口第一天。"""
    s = stress.dropna()
    i0 = max(s.index.searchsorted(pd.Timestamp(peak)) - lookback, 0)
    w = s.iloc[i0:s.index.searchsorted(pd.Timestamp(trough), side="right")]
    hit = w[w >= level]
    return hit.index[0] if len(hit) else None


def early_warning(scores: dict[str, pd.Series], episodes: dict, level: float = WARN_LEVEL) -> pd.DataFrame:
    rows = []
    for name, (pk, tr) in episodes.items():
        row = {"区间": name, "高点": pk, "低点": tr}
        for k, s in scores.items():
            d = first_cross(s, pk, tr, level)
            idx = s.dropna().index
            row[f"{k} 首次≥{level}"] = d.date() if d is not None else None
            row[f"{k} 相对高点(交易日)"] = (int(idx.searchsorted(d) - idx.searchsorted(pd.Timestamp(pk)))
                                         if d is not None else None)
        rows.append(row)
    return pd.DataFrame(rows)
