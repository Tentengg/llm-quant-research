"""数据质量检查。返回结构化结果，管道运行完自动打印报告。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def check_prices(df: pd.DataFrame, calendar: pd.DatetimeIndex, name: str = "prices") -> dict:
    out: dict = {"name": name, "rows": len(df), "tickers": int(df["ticker"].nunique())}
    out["duplicates"] = int(df.duplicated(["date", "ticker"]).sum())
    out["nonpositive_prices"] = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    out["high_below_low"] = int((df["high"] < df["low"] * (1 - 1e-9)).sum())
    out["nan_close"] = int(df["close"].isna().sum())

    # 单日涨跌幅超过 ±60%：可能是数据错误，也可能是真实事件，列出来人工判断
    r = df.sort_values(["ticker", "date"]).groupby("ticker")["close"].pct_change()
    ext = df.loc[r.abs() > 0.6, ["date", "ticker"]].assign(ret=r[r.abs() > 0.6])
    out["extreme_moves"] = int(len(ext))
    out["extreme_examples"] = ext.head(10).to_dict("records")

    # 缺失交易日：每只股票在其首末日期之间，相对交易日历缺了多少天
    gaps = []
    for t, g in df.groupby("ticker"):
        span = calendar[(calendar >= g["date"].min()) & (calendar <= g["date"].max())]
        if len(span):
            miss = len(span.difference(pd.DatetimeIndex(g["date"].unique())))  # 只数交易日历内缺的天
            gaps.append((t, miss, miss / len(span), len(span)))
    gdf = pd.DataFrame(gaps, columns=["ticker", "missing_days", "missing_frac", "expected"])
    out["completeness"] = float(1 - gdf["missing_days"].sum() / max(1, gdf["expected"].sum()))
    out["worst_gaps"] = gdf.sort_values("missing_frac", ascending=False).head(5).to_dict("records")
    return out


def coverage(intervals: pd.DataFrame, have: set[str], calendar: pd.DatetimeIndex, start: str,
             prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """每年年初：指数成分中有多少只我们拿到了行情（衡量幸存者偏差有多严重）。

    with_data：该代码有任何行情；with_price：该代码在当天（前后 5 个交易日内）真的有价格。
    后者更严格 —— 代码有数据但只覆盖别的时期（如 FOXA 只有 2019 年后的新 Fox）不算。
    """
    from quant.data.universe import members_on

    dates_by_t = ({t: pd.DatetimeIndex(g["date"]) for t, g in prices.groupby("ticker")}
                  if prices is not None else {})
    rows = []
    for y in range(pd.Timestamp(start).year, calendar.max().year + 1):
        d = calendar[calendar >= pd.Timestamp(f"{y}-01-01")]
        if not len(d):
            continue
        m = members_on(intervals, d[0])
        row = {"year": y, "members": len(m), "with_data": sum(t in have for t in m),
               "coverage": np.mean([t in have for t in m])}
        if prices is not None:
            lo, hi = d[0] - pd.Timedelta(days=7), d[0] + pd.Timedelta(days=7)
            ok = [t in dates_by_t and ((dates_by_t[t] >= lo) & (dates_by_t[t] <= hi)).any() for t in m]
            row.update({"with_price": int(sum(ok)), "coverage_pit": float(np.mean(ok))})
        rows.append(row)
    return pd.DataFrame(rows)


def low_liquidity_members(prices: pd.DataFrame, intervals: pd.DataFrame, max_median_dv: float = 5e6) -> pd.DataFrame:
    """成员期内日成交额中位数低于阈值的 (代码, 成员期)。标普 500 成分几乎不可能这么冷清，
    出现了多半是代码对应到了别的公司，需要人工核查。"""
    rows = []
    by = dict(tuple(prices.groupby("ticker")))
    for t, s, e in intervals.itertuples(index=False):
        g = by.get(t)
        if g is None:
            continue
        sel = (g["date"] >= s) & (True if pd.isna(e) else (g["date"] < e))
        if sel.sum() >= 20:
            med = float(g.loc[sel, "dollar_volume"].median())
            if med < max_median_dv:
                rows.append((t, s, e, int(sel.sum()), med))
    return pd.DataFrame(rows, columns=["ticker", "start", "end", "rows", "median_dollar_volume"])


def print_report(r: dict) -> None:
    print(f"\n== 质量检查：{r['name']} ==")
    print(f"行数 {r['rows']:,}，标的 {r['tickers']}，完整率 {r['completeness']:.4%}")
    print(f"重复 {r['duplicates']}，非正价格 {r['nonpositive_prices']}，最高<最低 {r['high_below_low']}，"
          f"收盘缺失 {r['nan_close']}，单日 ±60% 异动 {r['extreme_moves']}")
    for e in r["extreme_examples"][:5]:
        print(f"   异动示例 {e['date'].date()} {e['ticker']} {e['ret']:+.1%}")
    for g in r["worst_gaps"][:3]:
        print(f"   缺口最大 {g['ticker']}：缺 {g['missing_days']} 天（{g['missing_frac']:.1%}）")
