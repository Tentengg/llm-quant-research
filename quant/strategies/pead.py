"""策略 B 雏形：财报公告后漂移（PEAD）。

经济学依据：投资者对盈利信息反应不足（注意力有限、锚定旧预期），财报超预期后股价会继续漂移数周。
钱来自反应慢的投资者和被动调仓资金。

信号（第 t 天，只用 t 及以前已公开的信息；财报从公告后第一个交易日收盘起可用）：
- sue：EPS 超预期幅度（%）
- ear：公告期超额收益（公告前收盘 → 可用日收盘，减 SPY）——市场对这份财报的"投票"
组合：在"最近 hold_days 内公布过财报"的股票里，按得分排名，前 q 做多、后 q 做空，等权；
SPY 对冲剩余 Beta；每周调仓一次。

事先登记的配置（共 6 个）：hold_days ∈ {20, 40, 60} × score ∈ {sue, sue+ear}。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class PEADParams:
    hold_days: int = 40
    score: str = "sue_ear"      # "sue" 或 "sue_ear"
    q: float = 0.2
    gross_per_side: float = 1.0
    max_weight: float = 0.03
    rebalance_every: int = 5
    min_names: int = 10


def grid() -> dict[str, PEADParams]:
    return {f"h{h}_{s}": PEADParams(hold_days=h, score=s) for h in (20, 40, 60) for s in ("sue", "sue_ear")}


def weights(ds: pd.DataFrame, p: PEADParams) -> pd.DataFrame:
    """ds：stock_features.build_dataset 的输出（含 sue、ear、days_since_earn 的横截面排名、beta）。
    注意 ds 里的财报特征是排名（0–1）；days_since_earn 的原始天数用 earn_age 列（若有）判断。"""
    need = ["sue_raw", "ear_raw", "earn_age", "beta"]
    df = ds[need].dropna(subset=["sue_raw", "earn_age"])
    df = df[df["earn_age"] < p.hold_days]
    dates = sorted(df.index.get_level_values("date").unique())
    rebal = set(dates[::p.rebalance_every])
    rows = {}
    for d, g in df.groupby(level="date"):
        if d not in rebal or len(g) < p.min_names:
            continue
        g = g.droplevel("date")
        s = g["sue_raw"].rank(pct=True)
        if p.score == "sue_ear" and g["ear_raw"].notna().any():
            s = (s + g["ear_raw"].rank(pct=True).fillna(0.5)) / 2
        longs, shorts = s.index[s > 1 - p.q], s.index[s <= p.q]
        if len(longs) == 0 or len(shorts) == 0:
            continue
        w = pd.Series(0.0, index=g.index)
        w[longs] = min(p.gross_per_side / len(longs), p.max_weight)
        w[shorts] = -min(p.gross_per_side / len(shorts), p.max_weight)
        beta = g["beta"].fillna(1.0).clip(0.2, 3.0)
        w["SPY"] = -float((w.reindex(beta.index).fillna(0) * beta).sum())
        rows[d] = w
    return pd.DataFrame(rows).T.fillna(0.0)
