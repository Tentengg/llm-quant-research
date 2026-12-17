"""个股行情修复：补下残缺数据、剔除"代码被别的公司复用"的行情、剔除残桩。

批量下载之后由 prices.build_stocks 自动调用；也可以单独对已有文件重跑：
    uv run python -m quant.data.pipeline --only repair

规则（都只依赖 成员区间 + Yahoo 返回的日期，可复现）：
1. 残缺重下：成员期内（2008 年起）应有交易日里，行情不足 80% 且缺口 ≥ 20 天的代码，
   以及完全没数据的代码，逐只重下（带停顿、冷却后再试一轮），比原来多才替换。
2. 残桩：重下后总行数 < 30 而成员期应有 ≥ 60 个交易日 —— Yahoo 对很多刚退市的股票只保留
   最后一条报价（EA、AVB、KVUE 等），这种数据没有用，整只剔除，记为 stub。
3. 代码复用：Yahoo 一个代码只给"当前这只上市证券"的历史。设 L = 该代码行情的第一天。
   一段已结束的成员期 [start, end) 若 L > max(start, 数据起点) + 30 天，说明 Yahoo 的序列
   并不覆盖这段成员期 —— 这段成员属于另一只（已退市的）证券，称为"孤儿成员期"。
   当前仍在指数内的成员期（end 为空）一律认为属于当前序列。
   - 没有任何成员期属于当前序列：整只剔除（other_listing），如 Q 之外的 SPLS、APC、BBBY、SUN。
   - 部分属于（如 CEG：2012 年前是 Constellation Energy Group，2022 年起是新的 CEG）：
     只保留 [第一段所属成员期开始 − 400 个交易日, ∞) 的行，并去掉落在孤儿成员期
     [start, end + 30 天) 里的行，保证旧成员永远拿不到新公司的价格。
   - Yahoo 把新证券的更早历史也挂在旧代码下时，日期规则失效，用 OTHER_LISTING_OVERRIDES 显式指定。
"""
from __future__ import annotations

import logging

import pandas as pd

from quant.config import settings
from quant.data import prices, storage, universe

log = logging.getLogger(__name__)

PRE_BUFFER_TD = 400       # 所属成员期之前保留的交易日（给特征留回看期）
POST_BUFFER_DAYS = 30     # 孤儿成员期结束后再多剔除的自然日
LISTING_SLACK_DAYS = 30   # 序列起点晚于成员期开始多少天以内仍算覆盖（新股/分拆的 when-issued 等）
STUB_MAX_ROWS = 30
STUB_MIN_EXPECTED = 60
SHORT_FRAC = 0.8
SHORT_MIN_GAP = 20

# 自动规则看不出来的复用：Yahoo 把新上市证券的更早历史也挂在这个代码下（序列从 2008 年就有），
# 但价格/成交额与原成分股完全对不上。由 quality.low_liquidity_members 诊断出来（成员期日成交额
# 中位数 < $5M，标普 500 成分不可能这么冷清），逐个核实后列在这里：
#   {代码: 日期} = 结束日 ≤ 该日期的成员期属于已退市的原公司，与 Yahoo 现在的序列无关。
OTHER_LISTING_OVERRIDES: dict[str, str] = {
    "CCU": "2008-07-31",   # Clear Channel Communications（2008 私有化）
    "CPWR": "2012-01-03",  # Compuware（2014 私有化）
    "EP": "2012-05-25",    # El Paso Corp（2012 被 Kinder Morgan 收购）
    "GENZ": "2011-04-04",  # Genzyme（2011 被 Sanofi 收购）
    "WEN": "2008-09-30",   # Wendy's International（2008 被 Triarc 合并；现在的 WEN 序列是 Triarc 的历史）
}


def trading_calendar() -> pd.DatetimeIndex:
    etf = storage.load("prices_etfs")
    return pd.DatetimeIndex(sorted(etf.loc[etf["ticker"] == "SPY", "date"].unique()))


def membership_days(iv_t: pd.DataFrame, cal: pd.DatetimeIndex, hist_start) -> pd.DatetimeIndex:
    """某只股票在 [hist_start, 日历末] 内作为成分的交易日（区间右端不含）。"""
    hs = pd.Timestamp(hist_start)
    sel = pd.Series(False, index=cal)
    for s, e in zip(iv_t["start"], iv_t["end"]):
        m = (cal >= max(s, hs)) & (True if pd.isna(e) else (cal < e))
        sel |= m
    return cal[sel.values]


def _shift_td(cal: pd.DatetimeIndex, d: pd.Timestamp, n: int) -> pd.Timestamp:
    """d 往前数 n 个交易日；超出日历时按 1.45 自然日/交易日估算。"""
    i = int(cal.searchsorted(d))
    if i - n >= 0:
        return cal[i - n]
    return d - pd.Timedelta(days=int(n * 1.45))


def reuse_mask(dates: pd.Series, iv_t: pd.DataFrame, cal: pd.DatetimeIndex, hist_start,
               override: str | None = None) -> tuple[pd.Series, str]:
    """返回 (保留哪些行的布尔序列, 状态)。状态：ok / trimmed / other_listing。见模块说明第 3 条。
    override：OTHER_LISTING_OVERRIDES 里的日期，结束日不晚于它的成员期强制视为孤儿。"""
    hs = pd.Timestamp(hist_start)
    keep = pd.Series(True, index=dates.index)
    if dates.empty:
        return keep, "ok"
    rel = iv_t[iv_t["end"].isna() | (iv_t["end"] > hs)]
    listing_start = dates.min()
    owned = []
    for s, e in zip(rel["start"], rel["end"]):
        if override is not None and pd.notna(e) and e <= pd.Timestamp(override):
            owned.append(False)
        elif pd.isna(e):
            owned.append(True)
        else:
            owned.append(bool(listing_start <= max(s, hs) + pd.Timedelta(days=LISTING_SLACK_DAYS)
                              and listing_start < e))
    if all(owned):
        return keep, "ok"
    if not any(owned):
        return pd.Series(False, index=dates.index), "other_listing"
    first = min(s for s, o in zip(rel["start"], owned) if o)
    keep &= dates >= _shift_td(cal, first, PRE_BUFFER_TD)
    for s, e, o in zip(rel["start"], rel["end"], owned):
        if not o:
            keep &= ~((dates >= s) & (dates < e + pd.Timedelta(days=POST_BUFFER_DAYS)))
    return keep, "trimmed"


def find_short(px: pd.DataFrame, iv: pd.DataFrame, tickers: list[str], cal: pd.DatetimeIndex, hist_start) -> list[str]:
    """完全没数据，或成员期覆盖不足的代码。"""
    have = {t: pd.DatetimeIndex(g["date"]) for t, g in px.groupby("ticker")}
    out = []
    for t, g in iv[iv["ticker"].isin(tickers)].groupby("ticker"):
        exp = membership_days(g, cal, hist_start)
        if t not in have:
            out.append(t)
            continue
        n = len(exp.intersection(have[t]))
        if n < SHORT_FRAC * len(exp) and len(exp) - n >= SHORT_MIN_GAP:
            out.append(t)
    return sorted(out)


def clean(px: pd.DataFrame, iv: pd.DataFrame, cal: pd.DatetimeIndex, hist_start) -> tuple[pd.DataFrame, dict[str, str]]:
    """应用残桩规则和代码复用规则。返回 (清洗后行情, {ticker: 处理结果})。"""
    status: dict[str, str] = {}
    keep_parts = []
    ivg = dict(tuple(iv.groupby("ticker")))
    for t, g in px.groupby("ticker", sort=False):
        iv_t = ivg.get(t)
        if iv_t is None:
            status[t] = "not_member"
            continue
        if len(g) < STUB_MAX_ROWS and len(membership_days(iv_t, cal, hist_start)) >= STUB_MIN_EXPECTED:
            status[t] = "stub"
            continue
        m, st = reuse_mask(g["date"], iv_t, cal, hist_start, OTHER_LISTING_OVERRIDES.get(t))
        status[t] = st
        if m.any():
            keep_parts.append(g[m.values])
    out = pd.concat(keep_parts, ignore_index=True) if keep_parts else px.iloc[:0]
    return out.sort_values(["ticker", "date"]).reset_index(drop=True), status


def run(px: pd.DataFrame | None = None, retry: bool = True) -> pd.DataFrame:
    hist_start = settings()["dates"]["stock_history_start"]
    iv = storage.load("sp500_intervals")
    cal = trading_calendar()
    needed = universe.tickers_since(iv, hist_start)
    if px is None:
        px = storage.load("prices_stocks")
    px = px[px["ticker"].isin(needed)]

    yahoo_rows: dict[str, int] = px.groupby("ticker").size().to_dict()
    if retry:
        short = find_short(px, iv, needed, cal, hist_start)
        log.info("需要逐只重下 %d 只（无数据或成员期覆盖不足）", len(short))
        got = prices.download_single(short, hist_start)
        replaced = []
        for t, d in got.items():
            if len(d) > yahoo_rows.get(t, 0):
                px = pd.concat([px[px["ticker"] != t], d], ignore_index=True)
                yahoo_rows[t] = len(d)
                replaced.append(t)
        log.info("重下后数据变多的 %d 只：%s", len(replaced), replaced)

    px, status = clean(px, iv, cal, hist_start)
    for k in ["stub", "other_listing", "trimmed"]:
        ts = sorted(t for t, s in status.items() if s == k)
        log.info("%s %d 只：%s", k, len(ts), ts)

    have = set(px["ticker"].unique())
    missing = pd.DataFrame({"ticker": sorted(set(needed) - have)})
    missing["reason"] = missing["ticker"].map(lambda t: status.get(t, "no_data"))
    missing["yahoo_rows"] = missing["ticker"].map(lambda t: int(yahoo_rows.get(t, 0)))
    storage.save(px, "prices_stocks")
    storage.save(missing, "prices_stocks_missing")
    log.info("个股行情：%d 只有数据，%d 只缺失 %s", len(have), len(missing),
             missing["reason"].value_counts().to_dict())
    return px
