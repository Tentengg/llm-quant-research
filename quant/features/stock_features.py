"""策略 A 的个股特征与预测目标。

所有特征都只用第 t 天收盘及以前的数据；目标 = 第 t+1 天开盘买入、持有 h 天（到 t+1+h 开盘）的
"行业中性"超额收益，与回测引擎的 next_open 成交方式完全对齐。

特征分三类：
1. 个股量价特征：每天在当日股票池内做横截面百分位排名（0–1），让模型学"相对强弱"而不是绝对水平；
2. 行业相对特征：个股指标减去同行业中位数；
3. 市场状态特征：所有股票同一个值（SPY 动量、VIX、压力分），让树模型学到"什么环境下哪些因子有效"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.data import Panel

STOCK_FEATURES = [
    "rev_1", "rev_5", "mom_21", "mom_63", "mom_126", "mom_252", "mom_12_1", "resid_mom_12_1",
    "vol_21", "vol_63", "beta_252", "idio_vol_63", "max_ret_21", "skew_63",
    "dist_52w_high", "dist_52w_low", "ma50_ratio", "overnight_21", "intraday_21",
    "log_adv", "abn_volume", "volume_trend", "amihud_21",
    "sec_rev_5", "sec_mom_63", "sec_mom_252",
]
MARKET_FEATURES = ["mkt_mom_21", "mkt_mom_126", "mkt_vol_21", "vix", "vix_term", "stress"]
# 财报特征（PEAD）：超预期幅度、公告期超额收益、连续超预期次数、距公告天数
EARN_FEATURES = ["sue", "sue_decay", "ear", "beat_streak", "days_since_earn"]
EARN_WINDOW = 63  # 财报信号的有效期（交易日，约一个季度）


def eligible_mask(p: Panel, member: pd.DataFrame, min_price: float, min_dv: float,
                  min_history: int = 252) -> pd.DataFrame:
    """当天可交易的股票池：当日是指数成分、真实股价 ≥ min_price、20 日均成交额 ≥ min_dv、上市满一年。"""
    adv20 = p.dollar_volume.rolling(20, min_periods=15).mean()
    hist = p.close.notna().cumsum()
    m = member.reindex(index=p.close.index, columns=p.close.columns).fillna(False).astype(bool)
    return m & (p.close_raw >= min_price) & (adv20 >= min_dv) & (hist >= min_history) & p.close.notna()


def _rolling_beta(r: pd.DataFrame, m: pd.Series, window: int) -> pd.DataFrame:
    mp = int(window * 0.8)
    mean_r = r.rolling(window, min_periods=mp).mean()
    mean_m = m.rolling(window, min_periods=mp).mean()
    cov = r.mul(m, axis=0).rolling(window, min_periods=mp).mean() - mean_r.mul(mean_m, axis=0)
    var = m.rolling(window, min_periods=mp).var(ddof=0)
    return cov.div(var, axis=0)


def _sector_demean(x: pd.DataFrame, sectors: pd.Series, elig: pd.DataFrame) -> pd.DataFrame:
    """减去当日同行业（股票池内）中位数。"""
    x = x.where(elig)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for s, cols in sectors.groupby(sectors).groups.items():
        cols = [c for c in cols if c in x.columns]
        if cols:
            sub = x[cols]
            out[cols] = sub.sub(sub.median(axis=1), axis=0)
    return out


def raw_stock_features(p: Panel, mkt_close: pd.Series, sectors: pd.Series, elig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c, o, dv = p.close, p.open, p.dollar_volume
    r = c.pct_change(fill_method=None)
    m = mkt_close.reindex(c.index).pct_change(fill_method=None)
    f: dict[str, pd.DataFrame] = {}
    f["rev_1"] = r
    f["rev_5"] = c / c.shift(5) - 1
    for n in (21, 63, 126, 252):
        f[f"mom_{n}"] = c / c.shift(n) - 1
    f["mom_12_1"] = c.shift(21) / c.shift(252) - 1
    beta = _rolling_beta(r, m, 252)
    resid = r - beta.shift(1).mul(m, axis=0)       # 用前一日的 Beta，避免当天信息进入 Beta 估计
    f["resid_mom_12_1"] = resid.rolling(231, min_periods=180).sum().shift(21)
    f["vol_21"] = r.rolling(21, min_periods=15).std()
    f["vol_63"] = r.rolling(63, min_periods=45).std()
    f["beta_252"] = beta
    f["idio_vol_63"] = resid.rolling(63, min_periods=45).std()
    f["max_ret_21"] = r.rolling(21, min_periods=15).max()
    f["skew_63"] = r.rolling(63, min_periods=45).skew()
    f["dist_52w_high"] = c / c.rolling(252, min_periods=200).max() - 1
    f["dist_52w_low"] = c / c.rolling(252, min_periods=200).min() - 1
    f["ma50_ratio"] = c / c.rolling(50, min_periods=40).mean() - 1
    f["overnight_21"] = np.log(o / c.shift(1)).rolling(21, min_periods=15).sum()
    f["intraday_21"] = np.log(c / o).rolling(21, min_periods=15).sum()
    adv20 = dv.rolling(20, min_periods=15).mean()
    f["log_adv"] = np.log(adv20)
    f["abn_volume"] = dv.rolling(5, min_periods=4).mean() / dv.rolling(63, min_periods=45).mean()
    f["volume_trend"] = adv20 / dv.rolling(252, min_periods=200).mean()
    f["amihud_21"] = np.log((r.abs() / dv.replace(0, np.nan)).rolling(21, min_periods=15).mean() * 1e9 + 1e-6)
    f["sec_rev_5"] = _sector_demean(f["rev_5"], sectors, elig)
    f["sec_mom_63"] = _sector_demean(f["mom_63"], sectors, elig)
    f["sec_mom_252"] = _sector_demean(f["mom_252"], sectors, elig)
    return f


def market_features(etf_close: pd.DataFrame, stress: pd.Series | None) -> pd.DataFrame:
    spy = etf_close["SPY"]
    out = pd.DataFrame(index=etf_close.index)
    out["mkt_mom_21"] = spy / spy.shift(21) - 1
    out["mkt_mom_126"] = spy / spy.shift(126) - 1
    out["mkt_vol_21"] = spy.pct_change(fill_method=None).rolling(21).std()
    out["vix"] = etf_close["^VIX"]
    out["vix_term"] = etf_close["^VIX"] / etf_close["^VIX3M"]
    out["stress"] = stress.reindex(etf_close.index) if stress is not None else np.nan
    return out


def forward_label(p: Panel, sectors: pd.Series, elig: pd.DataFrame, horizon: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(原始前瞻收益, 行业中性前瞻收益)。第 t 行 = t+1 开盘 → t+1+h 开盘。"""
    fwd = p.open.shift(-(horizon + 1)) / p.open.shift(-1) - 1
    fwd = fwd.where(elig)
    return fwd, _sector_demean(fwd, sectors, elig)


def build_dataset(p: Panel, etf_close: pd.DataFrame, member: pd.DataFrame, sectors: pd.Series,
                  stress: pd.Series | None, min_price: float, min_dv: float, horizons: tuple = (5, 20),
                  start: str = "2009-06-01", earnings: pd.DataFrame | None = None,
                  fundamentals: pd.DataFrame | None = None) -> pd.DataFrame:
    """长表：(date, ticker, sector, 特征..., y_raw_h, y_sec_h, y_rank_h)。只保留当日股票池内的行。"""
    sectors = sectors.reindex(p.close.columns).fillna("Unknown")
    elig = eligible_mask(p, member, min_price, min_dv)
    raw = raw_stock_features(p, etf_close["SPY"], sectors, elig)
    feat_names = list(STOCK_FEATURES)
    if earnings is not None and len(earnings):
        raw.update(earnings_features(p, earnings, etf_close["SPY"]))
        feat_names += EARN_FEATURES
    if fundamentals is not None and len(fundamentals):
        from quant.features.fundamental_features import FUND_FEATURES, daily_fundamentals
        raw.update(daily_fundamentals(p, fundamentals))
        feat_names += FUND_FEATURES
    sl = slice(pd.Timestamp(start), None)
    E = elig.loc[sl]
    idx = E.stack()
    idx = idx[idx].index
    cols = {}
    for k in feat_names:
        # 横截面百分位排名：只在当日股票池内排名
        cols[k] = raw[k].loc[sl].where(E).rank(axis=1, pct=True).stack().reindex(idx).astype("float32")
    df = pd.DataFrame(cols, index=idx)
    df.index.names = ["date", "ticker"]
    mf = market_features(etf_close, stress).reindex(E.index)
    df = df.join(mf.astype("float32"), on="date")
    # 多个持有期的目标：h 日（t+1 开盘 → t+1+h 开盘）原始收益、行业中性收益、行业中性收益的横截面排名
    for h in horizons:
        y_raw, y_sec = forward_label(p, sectors, elig, h)
        df[f"y_raw_{h}"] = y_raw.loc[sl].stack().reindex(idx).astype("float32").values
        df[f"y_sec_{h}"] = y_sec.loc[sl].stack().reindex(idx).astype("float32").values
        df[f"y_rank_{h}"] = (df.groupby(level="date")[f"y_sec_{h}"].rank(pct=True) - 0.5).astype("float32")
    if earnings is not None and len(earnings):
        # 原始（未排名）财报数值，供事件驱动策略（PEAD）直接使用
        for src, dst in (("sue", "sue_raw"), ("ear", "ear_raw"), ("days_since_earn", "earn_age")):
            df[dst] = raw[src].loc[sl].stack().reindex(idx).astype("float32").values
    df["sector"] = sectors.reindex(df.index.get_level_values("ticker")).values
    df["beta"] = raw["beta_252"].loc[sl].stack().reindex(idx).astype("float32").values
    return df


def earnings_features(p: Panel, earnings: pd.DataFrame, mkt_close: pd.Series) -> dict[str, pd.DataFrame]:
    """财报特征（宽表）。时点规则：第 d 天公布 → 第 d 天之后的第一个交易日收盘起可用（保守，见 quant/data/earnings.py）。
    公告期超额收益 ear = 公告前一交易日收盘 → 可用日收盘，个股收益减 SPY 收益。"""
    cal = p.close.index
    idx = {k: np.full(p.close.shape, np.nan, dtype="float64") for k in ("sue", "ear", "beat_streak", "age")}
    col_pos = {t: j for j, t in enumerate(p.close.columns)}
    C = p.close.to_numpy()
    mk = mkt_close.reindex(cal).to_numpy()
    for t, g in earnings.groupby("ticker"):
        j = col_pos.get(t)
        if j is None:
            continue
        g = g.sort_values("announce_date")
        streak = (g["surprise_pct"] > 0).astype(int).rolling(4, min_periods=1).sum().to_numpy()
        for (d, sp), st in zip(g[["announce_date", "surprise_pct"]].itertuples(index=False), streak):
            a = cal.searchsorted(d, side="right")          # d 之后的第一个交易日
            pre = cal.searchsorted(d, side="left") - 1     # d 之前的最后一个交易日
            if a >= len(cal) or pre < 0:
                continue
            end = min(a + EARN_WINDOW, len(cal))
            ear = (C[a, j] / C[pre, j] - 1) - (mk[a] / mk[pre] - 1)
            idx["sue"][a:end, j] = np.clip(sp, -100, 100)
            idx["ear"][a:end, j] = ear
            idx["beat_streak"][a:end, j] = st
            idx["age"][a:end, j] = np.arange(end - a)
    mk_df = lambda k: pd.DataFrame(idx[k], index=cal, columns=p.close.columns)
    sue, age = mk_df("sue"), mk_df("age")
    return {"sue": sue, "sue_decay": sue * np.exp(-age / 21), "ear": mk_df("ear"),
            "beat_streak": mk_df("beat_streak"), "days_since_earn": age}

