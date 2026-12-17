"""每只有行情的股票的 GICS 一级行业（11 个，名称同维基百科）。

输出 data/sp500_sectors.parquet：ticker, sector, source
来源优先级：
1. wikipedia：维基百科当前成分表（GICS 原文）
2. yahoo：yfinance Ticker(t).info["sector"]，按 YAHOO_TO_GICS 换成 GICS 名称
   （结果缓存在 data/yf_sector_cache.parquet，重跑不重复请求；请求之间停顿）
3. corr：以上都拿不到时，用最近 504 个交易日的日收益，计算相对 SPY 的超额收益与各行业 SPDR ETF
   超额收益的相关系数，取最高者。用超额收益是因为原始收益里市场因子占主导，会把大多数股票
   都判给 XLK/XLI 这类"最像大盘"的行业。
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from quant.data import storage

log = logging.getLogger(__name__)

GICS_SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
                "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities"]

YAHOO_TO_GICS = {
    "Technology": "Information Technology",
    "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Healthcare": "Health Care",
    "Basic Materials": "Materials",
    "Communication Services": "Communication Services",
    "Energy": "Energy",
    "Industrials": "Industrials",
    "Real Estate": "Real Estate",
    "Utilities": "Utilities",
}

SECTOR_ETFS = {
    "XLK": "Information Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care",
    "XLI": "Industrials", "XLY": "Consumer Discretionary", "XLP": "Consumer Staples", "XLU": "Utilities",
    "XLB": "Materials", "XLRE": "Real Estate", "XLC": "Communication Services",
}
CACHE = "yf_sector_cache"
CORR_WINDOW = 504
CORR_MIN_OBS = 120


def yahoo_sectors(tickers: list[str], pause: float = 1.0) -> dict[str, str | None]:
    """yfinance 行业（Yahoo 原始名称），带缓存。失败记为 None，也写入缓存，避免反复请求。"""
    import yfinance as yf

    cache = storage.load(CACHE) if storage.exists(CACHE) else pd.DataFrame(columns=["ticker", "yahoo_sector"])
    known = dict(zip(cache["ticker"], cache["yahoo_sector"]))
    todo = [t for t in tickers if t not in known]
    log.info("Yahoo 行业：缓存命中 %d，需要请求 %d", len(tickers) - len(todo), len(todo))
    for i, t in enumerate(todo):
        sector = None
        for attempt in range(2):
            try:
                sector = (yf.Ticker(t).info or {}).get("sector") or None
                break
            except Exception as e:  # 限流/网络问题：等一会儿再试一次
                log.warning("%s 行业获取失败（第 %d 次）：%s", t, attempt + 1, e)
                time.sleep(10 * (attempt + 1))
        known[t] = sector
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            storage.save(pd.DataFrame({"ticker": list(known), "yahoo_sector": list(known.values())}), CACHE)
            log.info("Yahoo 行业进度 %d/%d", i + 1, len(todo))
        time.sleep(pause)
    return {t: known.get(t) for t in tickers}


def corr_sectors(px: pd.DataFrame, etf: pd.DataFrame, tickers: list[str]) -> dict[str, str]:
    """按超额收益相关性把股票分到最像的行业 ETF。数据不足的不返回。"""
    if not tickers:
        return {}
    er = etf[etf["ticker"].isin(list(SECTOR_ETFS) + ["SPY"])].pivot(index="date", columns="ticker", values="close")
    er = np.log(er).diff()
    sr = np.log(px[px["ticker"].isin(tickers)].pivot(index="date", columns="ticker", values="close")).diff()
    spy = er.pop("SPY")
    ex_etf = er.sub(spy, axis=0)
    ex_stk = sr.sub(spy.reindex(sr.index), axis=0)
    out = {}
    for t in ex_stk.columns:
        s = ex_stk[t].dropna().tail(CORR_WINDOW)
        if len(s) < CORR_MIN_OBS:
            continue
        c = ex_etf.reindex(s.index).corrwith(s, min_periods=CORR_MIN_OBS).dropna()
        if len(c):
            out[t] = SECTOR_ETFS[c.idxmax()]
    return out


def build(use_yahoo: bool = True) -> pd.DataFrame:
    px = storage.load("prices_stocks")
    etf = storage.load("prices_etfs")
    cur = storage.load("sp500_current_info")
    tickers = sorted(px["ticker"].unique())
    wiki = dict(zip(cur["ticker"], cur["sector"]))

    rows = {t: (wiki[t], "wikipedia") for t in tickers if t in wiki}
    rest = [t for t in tickers if t not in rows]
    if use_yahoo and rest:
        for t, ys in yahoo_sectors(rest).items():
            g = YAHOO_TO_GICS.get(ys) if ys else None
            if g:
                rows[t] = (g, "yahoo")
    rest = [t for t in tickers if t not in rows]
    for t, g in corr_sectors(px, etf, rest).items():
        rows[t] = (g, "corr")

    out = pd.DataFrame([(t, s, src) for t, (s, src) in sorted(rows.items())], columns=["ticker", "sector", "source"])
    bad = set(out["sector"]) - set(GICS_SECTORS)
    if bad:
        log.warning("出现非 GICS 行业名：%s", bad)
    storage.save(out, "sp500_sectors")
    unlabeled = sorted(set(tickers) - set(out["ticker"]))
    log.info("行业标签 %d/%d 只，来源 %s；无法判定 %d 只 %s", len(out), len(tickers),
             out["source"].value_counts().to_dict(), len(unlabeled), unlabeled)
    return out


def corr_accuracy() -> float:
    """在维基百科有 GICS 行业的当前成分上检验相关性方法的准确率（诊断用）。"""
    px = storage.load("prices_stocks")
    cur = storage.load("sp500_current_info")
    wiki = dict(zip(cur["ticker"], cur["sector"]))
    pred = corr_sectors(px, storage.load("prices_etfs"), sorted(set(px["ticker"]) & set(wiki)))
    return float(np.mean([wiki[t] == s for t, s in pred.items()])) if pred else float("nan")
