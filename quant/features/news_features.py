"""新闻打分 → 按时点对齐的日度特征（每个 交易日 × 代码），以及市场整体的宏观/地缘新闻日度汇总。

时点规则：UTC 时间 T 发布的新闻，归到"收盘时间晚于 T + 5 分钟"的第一个美股交易日（收盘 16:00 美东；
已知的半日市 13:00），否则顺延到下一个交易日。第 d 天的特征只用归到 ≤ d 的新闻，
即 d 收盘时已经公开的信息；信号在 d+1 开盘成交（回测引擎的 next_open）。
交易日历 = data/prices_etfs.parquet 里 SPY 的日期；日历之后用工作日补足（实盘时周末的新闻归到下周一）。

特征（都只用过去的数据：滚动窗口按交易日计、基线用 shift(1) 之后的 60 日均值，没有全样本统计量）：
- news_s1 / news_s5 / news_s20：direction × magnitude × relevance × confidence 的 1/5/20 日滚动和
- news_n1 / news_n5 / news_n20：新闻条数
- news_abn1 / news_abn5：异常新闻量 = log(1+近 1/5 日日均条数) − log(1+过去 60 日日均条数)
- news_age：距最近一条新闻的交易日数（从未有过为 NaN）
- news_cnt5_<事件类型>：近 5 日各事件类型条数
没有出现在输出里的 (日期, 代码) = 近 60 个交易日没有新闻，下游按 0 处理。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from quant.llm.news_scorer import EVENT_TYPES, HAIKU_MODEL, MARKET, MODEL_RANK, OPUS_MODEL  # noqa: F401

NY = "America/New_York"
DELAY = pd.Timedelta(minutes=5)
WINDOWS = (1, 5, 20)
BASELINE = 60
MACRO_TYPES = ("macro_policy", "geopolitical")


# ---------------------------------------------------------------------------
# 交易日历与收盘时间
# ---------------------------------------------------------------------------
def trading_calendar(etf_prices: pd.DataFrame | None = None) -> pd.DatetimeIndex:
    if etf_prices is None:
        from quant.data import storage

        etf_prices = storage.load("prices_etfs")
    d = pd.to_datetime(etf_prices.loc[etf_prices["ticker"] == "SPY", "date"]).dt.normalize()
    return pd.DatetimeIndex(sorted(d.unique()), name="date")


def _thanksgiving(year: int) -> dt.date:
    nov1 = dt.date(year, 11, 1)
    first_thu = nov1 + dt.timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + dt.timedelta(weeks=3)


def is_early_close(d: pd.Timestamp) -> bool:
    """NYSE 常规半日市（13:00 收盘）：7 月 3 日、感恩节次日、12 月 24 日（当天是交易日时）。
    少数年份 7/3 或 12/24 其实是全天交易——这时按 13:00 处理只会更保守（晚一天用），不会偷看。"""
    d = pd.Timestamp(d).date()
    return (d.month == 7 and d.day == 3) or (d.month == 12 and d.day == 24) or \
        (d == _thanksgiving(d.year) + dt.timedelta(days=1))


def close_times_utc(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    hours = np.array([13 if is_early_close(d) else 16 for d in calendar])
    local = pd.DatetimeIndex(calendar).normalize() + pd.to_timedelta(hours, unit="h")
    return local.tz_localize(NY).tz_convert("UTC")


def extend_calendar(calendar: pd.DatetimeIndex, days: int = 10) -> pd.DatetimeIndex:
    """日历之后补若干个工作日（不知道未来节假日，实盘时足够用；历史部分完全由 SPY 日期决定）。"""
    if len(calendar) == 0:
        return calendar
    extra = pd.bdate_range(calendar[-1] + pd.Timedelta(days=1), periods=days)
    return pd.DatetimeIndex(calendar.append(extra), name="date")


def assign_trading_day(created_at, calendar: pd.DatetimeIndex, delay: pd.Timedelta = DELAY) -> pd.Series:
    """每条新闻 → 可以使用它的交易日（该日收盘 > 发布时间 + delay）。超出日历的为 NaT。"""
    ts = pd.to_datetime(pd.Series(created_at), utc=True)
    closes = close_times_utc(calendar)
    t_ns = (ts + delay).dt.as_unit("ns").array.asi8
    idx = np.searchsorted(closes.as_unit("ns").asi8, t_ns, side="right")
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    ok = (idx < len(calendar)) & ts.notna().to_numpy()
    out[ok] = calendar.to_numpy()[idx[ok]]
    return out


# ---------------------------------------------------------------------------
# 打分预处理
# ---------------------------------------------------------------------------
def prefer_best_model(scores: pd.DataFrame) -> pd.DataFrame:
    """同一篇文章有多个模型的打分时只用排名最靠前的那个（Opus > gpt-6-luna > Haiku，见 MODEL_RANK）；
    不在 MODEL_RANK 里的模型丢弃。"""
    if scores.empty:
        return scores
    rank = scores["model"].map(MODEL_RANK)
    best = rank.groupby(scores["id"]).transform("min")
    return scores[rank.notna() & (rank == best)]


def _prep(scores: pd.DataFrame, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    real = pd.DatetimeIndex(calendar).normalize()
    s = prefer_best_model(scores).copy()
    s["date"] = assign_trading_day(s["created_at"], extend_calendar(real)).to_numpy()
    s = s[s["date"].notna() & (s["date"] <= real[-1])] if len(real) else s.iloc[:0]
    s["signal"] = s["direction"].astype(float) * s["magnitude"].astype(float) * \
        s["relevance"].astype(float) * s["confidence"].astype(float)
    return s, real


def _wide(s: pd.DataFrame, values: str | None, cal: pd.DatetimeIndex, cols, agg="sum") -> pd.DataFrame:
    if values is None:
        w = s.groupby(["date", "ticker"]).size().unstack("ticker")
    else:
        w = s.groupby(["date", "ticker"])[values].agg(agg).unstack("ticker")
    return w.reindex(index=cal, columns=cols).fillna(0.0).astype("float64")


# ---------------------------------------------------------------------------
# 个股特征
# ---------------------------------------------------------------------------
def stock_news_features(scores: pd.DataFrame, calendar: pd.DatetimeIndex,
                        tickers: list[str] | None = None, count_window: int = 5) -> pd.DataFrame:
    """scores：news_scores 表（id, model, ticker, created_at, event_type, direction, magnitude, surprise,
    relevance, confidence…）。返回长表 (date, ticker, 特征…)。"""
    s, cal = _prep(scores, calendar)
    s = s[s["ticker"] != MARKET]
    if tickers is not None:
        s = s[s["ticker"].isin(set(tickers))]
    if s.empty or len(cal) == 0:
        return pd.DataFrame(columns=["date", "ticker"])
    cols = pd.Index(sorted(s["ticker"].unique()), name="ticker")

    sig = _wide(s, "signal", cal, cols)
    cnt = _wide(s, None, cal, cols)
    feats: dict[str, pd.DataFrame] = {}
    for w in WINDOWS:
        feats[f"news_s{w}"] = sig.rolling(w, min_periods=1).sum()
        feats[f"news_n{w}"] = cnt.rolling(w, min_periods=1).sum()
    base = cnt.shift(1).rolling(BASELINE, min_periods=20).mean()
    feats["news_abn1"] = np.log1p(cnt) - np.log1p(base)
    feats["news_abn5"] = np.log1p(feats["news_n5"] / 5) - np.log1p(base)
    pos = np.arange(len(cal), dtype=float)[:, None]
    last = pd.DataFrame(np.where(cnt.to_numpy() > 0, pos, np.nan), index=cal, columns=cols).ffill()
    feats["news_age"] = pos - last
    for et in EVENT_TYPES:
        c = _wide(s[s["event_type"] == et], None, cal, cols)
        feats[f"news_cnt{count_window}_{et}"] = c.rolling(count_window, min_periods=1).sum()

    active = (cnt.rolling(BASELINE, min_periods=1).sum() > 0).stack(future_stack=True)  # 近 60 日有新闻才输出
    keep = active[active].index
    out = pd.DataFrame({k: v.stack(future_stack=True).reindex(keep) for k, v in feats.items()}, index=keep)
    out.index.names = ["date", "ticker"]
    return out.reset_index()


# ---------------------------------------------------------------------------
# 市场整体（宏观政策 + 地缘政治）
# ---------------------------------------------------------------------------
def market_news_features(scores: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """每个交易日一行：宏观/地缘新闻条数、语气（market_direction × magnitude × confidence）的 1/5/20 日和、
    只算负面部分的 5/20 日和、意外度加权的负面和、异常新闻量。给压力分（策略 D）用。"""
    s, cal = _prep(scores, calendar)
    s = s[(s["ticker"] == MARKET) & s["event_type"].isin(MACRO_TYPES)]
    out = pd.DataFrame(index=cal)
    out.index.name = "date"
    if len(cal) == 0:
        return out.reset_index()
    tone = s["direction"].astype(float) * s["magnitude"].astype(float) * s["confidence"].astype(float)
    s = s.assign(tone=tone, neg=tone.clip(upper=0.0),
                 neg_surprise=tone.clip(upper=0.0) * (1 + s["surprise"].astype(float)))
    g = s.groupby("date")
    n = g.size().reindex(cal, fill_value=0).astype(float)
    t = g["tone"].sum().reindex(cal, fill_value=0.0)
    neg = g["neg"].sum().reindex(cal, fill_value=0.0)
    negs = g["neg_surprise"].sum().reindex(cal, fill_value=0.0)
    for w in WINDOWS:
        out[f"macro_n{w}"] = n.rolling(w, min_periods=1).sum()
        out[f"macro_tone{w}"] = t.rolling(w, min_periods=1).sum()
    for w in (5, 20):
        out[f"macro_neg{w}"] = neg.rolling(w, min_periods=1).sum()
        out[f"macro_negsurp{w}"] = negs.rolling(w, min_periods=1).sum()
    base = n.shift(1).rolling(BASELINE, min_periods=20).mean()
    out["macro_abn1"] = np.log1p(n) - np.log1p(base)
    out["macro_abn5"] = np.log1p(out["macro_n5"] / 5) - np.log1p(base)
    for et in MACRO_TYPES:
        c = s[s["event_type"] == et].groupby("date").size().reindex(cal, fill_value=0).astype(float)
        out[f"macro_cnt5_{et}"] = c.rolling(5, min_periods=1).sum()
    return out.reset_index()


# ---------------------------------------------------------------------------
def map_tickers(scores: pd.DataFrame) -> pd.DataFrame:
    """Benzinga 用的是当时的代码（ABC、ANTM…），统一换成项目里的当前代码（COR、ELV…），与 sp500_intervals 一致。"""
    from quant.data.universe import DATED_SYMBOL_MAP, map_symbol

    if scores.empty:
        return scores
    s = scores.copy()
    dated = {old for old, _, _ in DATED_SYMBOL_MAP}
    plain = {t: map_symbol(t) for t in s["ticker"].unique() if t != MARKET and t not in dated}
    s["ticker"] = s["ticker"].map(lambda t: plain.get(t, t))
    m = s["ticker"].isin(dated)
    if m.any():
        s.loc[m, "ticker"] = [map_symbol(t, pd.Timestamp(c).tz_convert(None))
                              for t, c in zip(s.loc[m, "ticker"], s.loc[m, "created_at"])]
    return s


def build(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读 news_scores + SPY 日历 → news_features_stock / news_features_market 两张表。"""
    from quant.data import storage
    from quant.llm.news_scorer import load_scores

    scores = map_tickers(load_scores())
    cal = trading_calendar()
    tickers = sorted(set(storage.load("sp500_intervals")["ticker"]))
    stock = stock_news_features(scores, cal, tickers)
    market = market_news_features(scores, cal)
    if save:
        storage.save(stock, "news_features_stock")
        storage.save(market, "news_features_market")
    return stock, market
