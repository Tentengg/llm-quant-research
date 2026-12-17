"""overnight_lev 数据：指数 ETF 与 2×/3× ETF 的日线开/收盘（Yahoo）、FRED 联邦基金利率、Alpaca 逐笔核对。

    uv run python -m quant.research.overnight_lev_data build     # 下载 → storage: prices_extra_overnight_lev / overnight_lev_rf
    uv run python -m quant.research.overnight_lev_data quality   # 早期开盘价质量检查（只看 ≤ 2019-12-31）
    uv run python -m quant.research.overnight_lev_data auction   # Alpaca SIP 逐笔：开/收盘集合竞价价 vs Yahoo 开/收盘

来源与口径
- Yahoo（quant.data.prices.download，只读使用）：SPY 1993-01-29 起、QQQ 1999-03-10 起（真实开盘价）；
  SSO/QLD 2006-06、UPRO 2009-06-25、TQQQ 2010-02-11。open/close 已按分红+拆股复权（开盘价用当天的复权因子，
  所以除息日的隔夜收益 = 开盘 / (前收盘 − 分红)，即持有者的总收益）；close_raw 为当时的真实收盘价。
  原始开盘价 open_raw = open × close_raw / close。
- 在 SPY/QQQ 上市之前无法构造隔夜收益（指数 ^GSPC/^NDX 的开盘价在 2005 年以前大多是前收盘的陈旧值，不是可成交价格）。
- FRED DFF（联邦基金有效利率，日度，1954 起；quant.data.macro.fetch_series，只读使用；FRED 超时则用 macro_raw 中同一序列）。
- Alpaca 历史逐笔（SIP，含成交条件码）：只取开发期样本日（2016–2019）与留出期之后的日子（≥ 2026-11-23），
  核对 Yahoo 开/收盘是否等于主上市交易所的开盘/收盘集合竞价价（不看任何 2020-01-01 – 2026-11-20 的数据）。
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from quant.config import ROOT, env
from quant.data import storage

log = logging.getLogger(__name__)
NAME = "prices_extra_overnight_lev"
RF_NAME = "overnight_lev_rf"
OUT = ROOT / "reports" / "research_overnight_lev"
DEV_END = pd.Timestamp("2019-12-31")
HO_START, HO_END = pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-20")
TICKERS = ["SPY", "QQQ", "SSO", "QLD", "UPRO", "TQQQ", "^VIX"]
NY = "America/New_York"
# 主上市交易所（SIP 交易所代码）：P = NYSE Arca；Nasdaq 在 2016–2019 年的 SIP 数据里是 T，之后是 Q
LISTING = {"SPY": ("P",), "QQQ": ("Q", "T"), "TQQQ": ("Q", "T"), "UPRO": ("P",), "SSO": ("P",), "QLD": ("P",)}


# ============================================================== 下载与读取
def build() -> None:
    from quant.data.macro import fetch_series
    from quant.data.prices import download

    if not storage.exists(NAME) or "--force" in sys.argv:
        df, missing = download(TICKERS, "1993-01-01", chunk=10)
        if missing:
            raise RuntimeError(f"下载失败：{missing}")
        storage.save(df, NAME)
    df = storage.load(NAME)
    try:
        rf = fetch_series("DFF").rename("DFF").rename_axis("date").reset_index()
    except Exception as e:  # noqa: BLE001  FRED 偶尔超时 → 用项目数据管道已下载的同一序列（macro_raw，只读）
        log.warning("FRED DFF 下载失败（%s），改用 macro_raw 里的 DFF", str(e)[:80])
        m = storage.load("macro_raw")
        rf = m[m["series"] == "DFF"][["date", "value"]].rename(columns={"value": "DFF"}).sort_values("date")
    storage.save(rf.reset_index(drop=True), RF_NAME)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {t: {"start": str(g["date"].min().date()), "end": str(g["date"].max().date()), "rows": int(len(g))}
            for t, g in df.groupby("ticker")}
    info["DFF"] = {"start": str(rf["date"].min().date()), "end": str(rf["date"].max().date())}
    (OUT / "data_build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


def load_wide(end: str | pd.Timestamp | None = None) -> dict:
    """返回 {open, close, open_raw, close_raw, rf_pct}：日期 × 代码宽表（SPY 交易日历），可截断到 end。
    rf_pct：DFF 年化 %，按"前一日值"对齐（t 日只知道 t−1 及以前公布的利率）。"""
    df = storage.load(NAME)
    piv = lambda f: df.pivot(index="date", columns="ticker", values=f).sort_index()
    close = piv("close")
    cal = close["SPY"].dropna().index
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    out = {k: piv(k).reindex(cal) for k in ["open", "close", "close_raw"]}
    out["open_raw"] = out["open"] * out["close_raw"] / out["close"]
    rf = storage.load(RF_NAME).set_index("date")["DFF"].sort_index()
    rf = rf.reindex(rf.index.union(cal)).ffill().shift(1).reindex(cal)      # 前一日公布值
    out["rf_pct"] = rf.ffill()
    return out


# ============================================================== 开盘价质量（开发期）
def quality() -> dict:
    w = load_wide(DEV_END)
    o, c, oraw, craw = w["open"], w["close"], w["open_raw"], w["close_raw"]
    rows = {}
    for t in ["SPY", "QQQ", "SSO", "QLD", "UPRO", "TQQQ"]:
        x = pd.DataFrame({"o": oraw[t], "c": craw[t], "pc": craw[t].shift(1)}).dropna()
        if x.empty:
            continue
        ron = (o[t] / c[t].shift(1) - 1).dropna()
        for nm, sl in {"全部": slice(None), "≤2000": slice(None, "2000-12-31"), "2001–2004": slice("2001", "2004"),
                       "2005–2019": slice("2005", "2019")}.items():
            xx, rr = x.loc[sl], ron.loc[sl]
            if len(xx) < 50:
                continue
            rows[f"{t} {nm}"] = {"天数": len(xx), "开盘=前收盘%": float((xx["o"] == xx["pc"]).mean() * 100),
                                 "开盘=收盘%": float((xx["o"] == xx["c"]).mean() * 100),
                                 "隔夜=0%": float((rr == 0).mean() * 100),
                                 "隔夜均值bp": float(rr.mean() * 1e4), "隔夜中位bp": float(rr.median() * 1e4),
                                 "隔夜波动(年化)": float(rr.std() * np.sqrt(252)),
                                 "最大隔夜跌%": float(rr.min() * 100), "最大隔夜涨%": float(rr.max() * 100)}
    tbl = pd.DataFrame(rows).T
    print(tbl.round(3).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_quality.md").write_text("# 开盘价质量（开发期 ≤ 2019，原始价格）\n\n" + tbl.round(3).to_markdown(),
                                         encoding="utf-8")
    return rows


# ============================================================== Alpaca 逐笔：集合竞价价核对
def _clients():
    from alpaca.data.historical import StockHistoricalDataClient
    key, sec = env("ALPACA_API_KEY"), env("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise RuntimeError("缺少 ALPACA_API_KEY / ALPACA_SECRET_KEY")
    return StockHistoricalDataClient(key, sec)


def _trades(c, sym: str, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockTradesRequest
    for attempt in range(4):
        try:
            df = c.get_stock_trades(StockTradesRequest(symbol_or_symbols=sym, start=t0.tz_convert("UTC").to_pydatetime(),
                                                       end=t1.tz_convert("UTC").to_pydatetime(), feed=DataFeed.SIP)).df
            return df.reset_index()
        except Exception as e:  # noqa: BLE001
            log.warning("%s %s 逐笔下载失败（%s），重试", sym, t0, str(e)[:80])
            time.sleep(5 * (attempt + 1))
    return pd.DataFrame()


def _daily_bars(c, syms: list[str], start: str, end: str) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Day,
                                           start=pd.Timestamp(start, tz=NY).to_pydatetime(),
                                           end=pd.Timestamp(end, tz=NY).to_pydatetime(),
                                           adjustment=Adjustment.RAW, feed=DataFeed.SIP)).df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    return df


def _has(conds, code: str) -> bool:
    return isinstance(conds, (list, tuple, np.ndarray)) and code in list(conds)


def auction_prints(tr: pd.DataFrame, listing: str, kind: str) -> dict:
    """从开/收盘附近的逐笔中找主上市交易所的集合竞价成交（开盘：条件 'O'；收盘：条件 '6'）
    与官方开/收盘价报告（'Q' 官方开盘 / 'M' 官方收盘）。"""
    if tr.empty:
        return {}
    x = tr[tr["exchange"].isin(listing)]
    code, off = ("O", "Q") if kind == "open" else ("6", "M")
    auc = x[x["conditions"].map(lambda v: _has(v, code))]
    offi = x[x["conditions"].map(lambda v: _has(v, off))]
    out = {}
    if len(auc):
        big = auc.loc[auc["size"].idxmax()]
        out["auction_px"], out["auction_size"] = float(big["price"]), float(big["size"])
    if len(offi):
        out["official_px"] = float(offi["price"].iloc[-1])
    return out


def auction(n_dev_days: int = 150, seed: int = 7) -> dict:
    """开发期（2016–2019）随机样本日 + 留出期之后的全部交易日（2026-11-23 起），四个品种。"""
    from quant.research.intraday import early_close_days
    w = load_wide()
    oraw, craw = w["open_raw"], w["close_raw"]
    cal = craw.index
    early = early_close_days(cal)
    dev_days = cal[(cal >= "2016-01-04") & (cal <= DEV_END)]
    dev_days = [d for d in dev_days if d not in early]
    rng = np.random.default_rng(seed)
    dev_pick = sorted(rng.choice(np.array(dev_days, dtype="datetime64[ns]"), size=n_dev_days, replace=False))
    post = [d for d in cal[cal >= "2026-11-23"] if d not in early]
    days = [pd.Timestamp(d) for d in dev_pick] + list(post)
    syms = ["SPY", "QQQ", "TQQQ", "UPRO"]
    c = _clients()
    rows = []
    for d in days:
        for s in syms:
            if pd.isna(craw.at[d, s]):
                continue
            base = pd.Timestamp(d).tz_localize(NY)
            o = _trades(c, s, base + pd.Timedelta("9h29m58s"), base + pd.Timedelta("9h30m15s"))
            cl = _trades(c, s, base + pd.Timedelta("15h59m58s"), base + pd.Timedelta("16h00m30s"))
            po, pc = auction_prints(o, LISTING[s], "open"), auction_prints(cl, LISTING[s], "close")
            reg = o[o["timestamp"] >= base + pd.Timedelta("9h30m")] if len(o) else o
            first = float(reg.sort_values("timestamp")["price"].iloc[0]) if len(reg) else np.nan
            rows.append({"date": d, "sym": s, "yahoo_open": float(oraw.at[d, s]), "yahoo_close": float(craw.at[d, s]),
                         "auc_open": po.get("auction_px", np.nan), "auc_open_size": po.get("auction_size", np.nan),
                         "off_open": po.get("official_px", np.nan), "first_trade_0930": first,
                         "auc_close": pc.get("auction_px", np.nan), "auc_close_size": pc.get("auction_size", np.nan),
                         "off_close": pc.get("official_px", np.nan)})
        log.info("%s 完成", pd.Timestamp(d).date())
    t = pd.DataFrame(rows)
    # Alpaca 日线（SIP，原始价格）：开发期 2016–2019 全部日子 + 留出期之后
    bars = pd.concat([_daily_bars(c, syms, "2016-01-01", "2019-12-31"),
                      _daily_bars(c, syms, "2026-11-21", "2026-12-04")], ignore_index=True)
    bars = bars.rename(columns={"symbol": "sym"})[["date", "sym", "open", "close"]]
    yo = oraw[syms].stack().rename("yahoo_open")
    yc = craw[syms].stack().rename("yahoo_close")
    yy = pd.concat([yo, yc], axis=1).reset_index().rename(columns={"level_1": "sym", "ticker": "sym"})
    m = bars.merge(yy, on=["date", "sym"], how="inner")
    m["d_open_bp"] = (m["open"] / m["yahoo_open"] - 1) * 1e4
    m["d_close_bp"] = (m["close"] / m["yahoo_close"] - 1) * 1e4
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "auction_check_trades.csv", index=False)
    m.to_csv(OUT / "auction_check_daily_bars.csv", index=False)
    return summarize_auction(t, m)


def summarize_auction(t: pd.DataFrame, m: pd.DataFrame) -> dict:
    def bp(a, b):
        return (a / b - 1) * 1e4
    t = t.copy()
    t["period"] = np.where(pd.to_datetime(t["date"]) <= DEV_END, "dev2016-19", "post2026-11-23")
    t["yo_vs_auc_bp"] = bp(t["yahoo_open"], t["auc_open"])
    t["yc_vs_auc_bp"] = bp(t["yahoo_close"], t["auc_close"])
    t["first_vs_auc_bp"] = bp(t["first_trade_0930"], t["auc_open"])
    summ = {}
    for (per, s), g in t.groupby(["period", "sym"]):
        summ[f"{per} {s}"] = {
            "天数": int(len(g)), "找到开盘竞价": int(g["auc_open"].notna().sum()), "找到收盘竞价": int(g["auc_close"].notna().sum()),
            "Yahoo开盘=竞价价(±0.5分)": float((abs(g["yahoo_open"] - g["auc_open"]) <= 0.005).mean()),
            "Yahoo收盘=竞价价(±0.5分)": float((abs(g["yahoo_close"] - g["auc_close"]) <= 0.005).mean()),
            "|Yahoo开盘−竞价| 均值bp": float(g["yo_vs_auc_bp"].abs().mean()),
            "|Yahoo收盘−竞价| 均值bp": float(g["yc_vs_auc_bp"].abs().mean()),
            "Yahoo开盘−竞价 均值bp": float(g["yo_vs_auc_bp"].mean()),
            "Yahoo收盘−竞价 均值bp": float(g["yc_vs_auc_bp"].mean()),
            "竞价股数中位": float(g["auc_close_size"].median()),
            "开盘偏差标准误bp": float(g["yo_vs_auc_bp"].std() / np.sqrt(g["yo_vs_auc_bp"].notna().sum())),
            "收盘偏差标准误bp": float(g["yc_vs_auc_bp"].std() / np.sqrt(g["yc_vs_auc_bp"].notna().sum())),
            "Yahoo开盘=9:30首笔(±0.5分)": float((abs(g["yahoo_open"] - g["first_trade_0930"]) <= 0.005).mean()),
        }
    m = m.copy()
    m["period"] = np.where(pd.to_datetime(m["date"]) <= DEV_END, "dev2016-19", "post2026-11-23")
    bars = {}
    for (per, s), g in m.groupby(["period", "sym"]):
        bars[f"{per} {s}"] = {"天数": int(len(g)),
                              "开盘完全一致%": float((g["d_open_bp"].abs() < 0.05).mean() * 100),
                              "收盘完全一致%": float((g["d_close_bp"].abs() < 0.05).mean() * 100),
                              "|开盘差|均值bp": float(g["d_open_bp"].abs().mean()),
                              "|收盘差|均值bp": float(g["d_close_bp"].abs().mean()),
                              "开盘差均值bp": float(g["d_open_bp"].mean()), "收盘差均值bp": float(g["d_close_bp"].mean())}
    res = {"逐笔竞价核对": summ, "Alpaca日线vsYahoo": bars}
    (OUT / "auction_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(summ).T.round(3).to_string())
    print(pd.DataFrame(bars).T.round(3).to_string())
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"build": build, "quality": quality, "auction": auction}[sys.argv[1]]()
