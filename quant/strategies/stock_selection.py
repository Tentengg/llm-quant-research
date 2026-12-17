"""策略 A：多空选股模型（滚动训练）+ 市场中性组合构建。

模型：
- LightGBM 回归，目标 = 当日行业中性 5 日收益的横截面排名（等价于直接优化排序，噪声远小于拟合收益本身）
- Ridge 线性模型作为第二个模型，两者预测值在每天横截面内各自排名后平均（集成）
- 滚动训练：每年年初只用此前数据训练一次，然后预测全年；训练集末尾剔除 horizon+1 天
  （这些样本的标签窗口会跨进预测期，不剔除就会泄露未来）

组合（策略 A 的仓位）：
- 每个行业内部按预测值排名：前 q 做多、后 q 做空（行业中性）
- 迟滞带：已持有的多头只有跌出前 2q 才卖出（空头同理），大幅降低换手
- 两边各 1 倍总仓位、等权；剩余 Beta 用 SPY 对冲（Beta 中性）
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from quant.features.fundamental_features import FUND_FEATURES
from quant.features.stock_features import EARN_FEATURES, MARKET_FEATURES, STOCK_FEATURES

FEATURES = STOCK_FEATURES + MARKET_FEATURES
# 默认特征：量价 + 财报 + 基本面。市场整体特征不默认使用（开发期加入后 IC 由 0.006 降到 0.002）
DEFAULT_FEATURES = tuple(STOCK_FEATURES + EARN_FEATURES + FUND_FEATURES)


@dataclass
class ModelParams:
    horizon: int = 20            # 预测持有期（交易日）；目标列 y_rank_{horizon}
    train_start: str = "2010-01-01"
    features: tuple = DEFAULT_FEATURES
    lgb_params: dict | None = None
    num_rounds: int = 300
    ridge_alpha: float = 10.0
    use_ridge: bool = True

    def lgb(self) -> dict:
        return self.lgb_params or dict(objective="regression", learning_rate=0.03, num_leaves=31,
                                       min_data_in_leaf=2000, feature_fraction=0.7, bagging_fraction=0.7,
                                       bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=42, num_threads=8)


def _xy(df: pd.DataFrame, p: "ModelParams"):
    X = df[list(p.features)].astype("float32")
    return X, df[f"y_rank_{p.horizon}"].astype("float32")


def walk_forward(ds: pd.DataFrame, years: list[int], p: ModelParams | None = None,
                 log=print) -> tuple[pd.Series, dict]:
    """返回每个 (date, ticker) 的集成预测分数（每天横截面排名，0–1），以及每年模型的特征重要性。"""
    p = p or ModelParams()
    dates = ds.index.get_level_values("date")
    cal = pd.DatetimeIndex(sorted(dates.unique()))
    preds, importance = [], {}
    for y in years:
        test_mask = dates.year == y
        if not test_mask.any():
            continue
        first_test = dates[test_mask].min()
        # 隔离带：训练样本的标签窗口（t+1 → t+1+h）必须在预测期开始前结束
        cut_pos = cal.searchsorted(first_test) - (p.horizon + 1)
        train_end = cal[cut_pos - 1]
        tr = ds[(dates >= pd.Timestamp(p.train_start)) & (dates <= train_end)].dropna(subset=[f"y_rank_{p.horizon}"])
        te = ds[test_mask]
        feats = list(p.features)
        mkt = [f for f in MARKET_FEATURES if f in feats]
        X, yv = _xy(tr, p)
        booster = lgb.train(p.lgb(), lgb.Dataset(X, yv), num_boost_round=p.num_rounds)
        s_lgb = pd.Series(booster.predict(te[feats].astype("float32")), index=te.index)
        importance[y] = pd.Series(booster.feature_importance("gain"), index=feats)
        parts = [s_lgb.groupby(level="date").rank(pct=True)]
        if p.use_ridge:
            Xf = X.fillna(0.5)  # 排名特征缺失时取中位
            mf = tr[mkt].mean()
            Xf[mkt] = X[mkt].fillna(mf)
            ridge = Ridge(alpha=p.ridge_alpha).fit(Xf, yv)
            Xt = te[feats].astype("float32").fillna(0.5)
            Xt[mkt] = te[mkt].astype("float32").fillna(mf)
            s_r = pd.Series(ridge.predict(Xt), index=te.index)
            parts.append(s_r.groupby(level="date").rank(pct=True))
        score = sum(parts) / len(parts)
        preds.append(score.groupby(level="date").rank(pct=True))
        log(f"  {y}: 训练 {tr.index.get_level_values('date').min().date()}–{train_end.date()} "
            f"({len(tr):,} 行) → 预测 {len(te):,} 行")
    return pd.concat(preds).sort_index().rename("score"), importance


def rank_ic(score: pd.Series, y: pd.Series) -> pd.Series:
    """每日 Rank IC：预测排名与实际（行业中性）收益排名的相关系数。"""
    df = pd.concat([score, y], axis=1, join="inner").dropna()
    return df.groupby(level="date").apply(lambda g: g.iloc[:, 0].corr(g.iloc[:, 1], method="spearman"))


def quantile_returns(score: pd.Series, y: pd.Series, q: int = 10) -> pd.DataFrame:
    """按预测分数分 q 组，各组平均（行业中性）前瞻收益。"""
    df = pd.concat([score.rename("s"), y.rename("y")], axis=1, join="inner").dropna()
    df["bucket"] = df.groupby(level="date")["s"].transform(lambda s: pd.qcut(s, q, labels=False, duplicates="drop"))
    return df.groupby(["date", "bucket"])["y"].mean().unstack()


@dataclass
class PortfolioParams:
    q: float = 0.10          # 每个行业前/后 10% 入选
    exit_mult: float = 2.0   # 迟滞带：跌出前 q×exit_mult 才卖出
    gross_per_side: float = 1.0
    max_weight: float = 0.03
    beta_hedge: str = "SPY"
    min_sector_size: int = 8
    rebalance_every: int = 5   # 每 5 个交易日调仓一次（每周）


def long_short_weights(ds: pd.DataFrame, score: pd.Series, pp: PortfolioParams | None = None) -> pd.DataFrame:
    """把每日预测分数变成目标仓位（日期 × 股票，外加 SPY 对冲列）。"""
    pp = pp or PortfolioParams()
    df = ds[["sector", "beta"]].join(score, how="inner").dropna(subset=["score"])
    # 行业内排名
    df["srank"] = df.groupby([df.index.get_level_values("date"), "sector"])["score"].rank(pct=True)
    df["n_sec"] = df.groupby([df.index.get_level_values("date"), "sector"])["score"].transform("size")
    df = df[df["n_sec"] >= pp.min_sector_size]
    rows = {}
    longs: set = set()
    shorts: set = set()
    all_dates = sorted(df.index.get_level_values("date").unique())
    rebal = set(all_dates[::pp.rebalance_every])
    for d, g in df.groupby(level="date"):
        if d not in rebal:
            continue
        g = g.droplevel("date")
        r = g["srank"]
        enter_l, keep_l = set(r.index[r > 1 - pp.q]), set(r.index[r > 1 - pp.q * pp.exit_mult])
        enter_s, keep_s = set(r.index[r <= pp.q]), set(r.index[r <= pp.q * pp.exit_mult])
        longs = (longs & keep_l) | enter_l
        shorts = (shorts & keep_s) | enter_s
        if not longs or not shorts:
            continue
        w = pd.Series(0.0, index=g.index)
        w[list(longs)] = min(pp.gross_per_side / len(longs), pp.max_weight)
        w[list(shorts)] = -min(pp.gross_per_side / len(shorts), pp.max_weight)
        beta = g["beta"].fillna(1.0).clip(0.2, 3.0)
        w["SPY"] = -float((w.reindex(beta.index).fillna(0) * beta).sum()) if pp.beta_hedge else 0.0
        rows[d] = w
    return pd.DataFrame(rows).T.fillna(0.0)
