"""快速事件反应检验（严格按 quant/research/fast_react_prereg.md 版本 1.1 执行）。

    uv run python -m quant.research.fast_react fetch   # 下载事件日的 IEX 分钟线（缓存，可续传）
    uv run python -m quant.research.fast_react eval    # 计算并输出结果
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.config import ROOT, data_dir, env
from quant.data import news, storage
from quant.features import news_features as NF
from quant.llm import news_scorer as ns

log = logging.getLogger("fast_react")
NY = "America/New_York"
A_SEG = ("2026-04-29", "2026-05-31")
B_START = "2026-06-01"
COST_RTH, COST_EXT, COST_HEDGE = 0.0010, 0.0030, 0.0002


def bars_dir():
    d = data_dir() / "minute_bars"
    d.mkdir(exist_ok=True)
    return d


def trading_days() -> pd.DatetimeIndex:
    e = storage.load("prices_etfs")
    return pd.DatetimeIndex(sorted(e.loc[e["ticker"] == "SPY", "date"].unique()))


def events() -> pd.DataFrame:
    """事先登记的事件筛选。"""
    sc = NF.map_tickers(NF.prefer_best_model(ns.load_scores()))
    sc = sc[sc["model"] == ns.OPENAI_MODEL]
    sc = sc[(sc["ticker"] != ns.MARKET) & (sc["relevance"] >= 0.5) & (sc["magnitude"] >= 2)
            & (sc["confidence"] >= 0.6) & (sc["direction"] != 0)].copy()
    syms = news.load().set_index("id")["symbols"].map(
        lambda s: {str(t).upper().replace(".", "-") for t in s} if s is not None else set())
    sc = sc[[t in syms.get(i, set()) for i, t in zip(sc["id"], sc["ticker"])]]
    sp = set(storage.load("sp500_current_info")["ticker"])
    sc = sc[sc["ticker"].isin(sp)]
    sc["t"] = pd.to_datetime(sc["created_at"], utc=True)
    sc["et_date"] = sc["t"].dt.tz_convert(NY).dt.normalize().dt.tz_localize(None)
    sc = sc.sort_values("t").drop_duplicates(["ticker", "et_date"], keep="first")
    return sc[["id", "ticker", "t", "et_date", "direction", "magnitude", "surprise", "event_type"]].reset_index(drop=True)


def _client():
    from alpaca.data.historical import StockHistoricalDataClient

    return StockHistoricalDataClient(env("ALPACA_API_KEY"), env("ALPACA_SECRET_KEY"))


def fetch(ev: pd.DataFrame) -> None:
    """每个事件日：下载 [当天 4:00, 之后第 2 个交易日 20:00]（美东）的分钟线，含 SPY。"""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cal = trading_days()
    c = _client()
    groups = ev.groupby("et_date")["ticker"].apply(lambda s: sorted(set(s)))
    for i, (d, tickers) in enumerate(groups.items(), 1):
        path = bars_dir() / f"{d.date()}.parquet"
        if path.exists():
            continue
        nxt = cal[cal > d]
        end_day = nxt[1] if len(nxt) > 1 else (nxt[0] if len(nxt) else d)
        start = pd.Timestamp(d.date()).tz_localize(NY) + pd.Timedelta(hours=4)
        end = min(pd.Timestamp(end_day.date()).tz_localize(NY) + pd.Timedelta(hours=20), pd.Timestamp.now(tz=NY))
        syms = sorted(set(tickers) | {"SPY"})
        frames = []
        for k in range(0, len(syms), 100):
            for attempt in range(4):
                try:
                    df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms[k:k + 100], timeframe=TimeFrame.Minute,
                                                           start=start.tz_convert("UTC").to_pydatetime(),
                                                           end=end.tz_convert("UTC").to_pydatetime(), feed=DataFeed.IEX)).df
                    frames.append(df.reset_index())
                    break
                except Exception as e:
                    log.warning("%s 下载失败（%s），重试", d.date(), str(e)[:80])
                    time.sleep(5 * (attempt + 1))
        if frames:
            out = pd.concat(frames, ignore_index=True)[["symbol", "timestamp", "open", "close", "volume"]]
            out.to_parquet(path, index=False)
        if i % 20 == 0:
            log.info("分钟线进度 %d/%d", i, len(groups))
        time.sleep(0.3)


def _regular_close(bars: pd.DataFrame, day: pd.Timestamp) -> float | None:
    """该交易日常规时段最后一根（开始时间 < 16:00）分钟线的收盘价。"""
    lo = pd.Timestamp(day.date()).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
    hi = pd.Timestamp(day.date()).tz_localize(NY) + pd.Timedelta(hours=16)
    s = bars[(bars.index >= lo) & (bars.index < hi)]
    return float(s["close"].iloc[-1]) if len(s) else None


def evaluate_events(ev: pd.DataFrame) -> pd.DataFrame:
    cal = trading_days()
    rows = []
    for d, g in ev.groupby("et_date"):
        path = bars_dir() / f"{d.date()}.parquet"
        if not path.exists():
            continue
        b = pd.read_parquet(path)
        b["ts"] = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert(NY)
        by = {s: x.set_index("ts").sort_index() for s, x in b.groupby("symbol")}
        spy = by.get("SPY")
        if spy is None:
            continue
        for e in g.itertuples():
            bars = by.get(e.ticker)
            if bars is None or bars.empty:
                continue
            t_et = e.t.tz_convert(NY)
            after = bars[bars.index >= t_et + pd.Timedelta(minutes=2)]
            if after.empty:
                continue
            ets = after.index[0]
            # 入场截止：新闻发布之后的第一个常规时段开盘 + 30 分钟（隔夜新闻 → 次日 10:00；盘中新闻 → 次日 10:00，
            # 实际几分钟内就入场，不受影响）
            opens = [pd.Timestamp(x.date()).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
                     for x in cal[cal >= pd.Timestamp(t_et.date())][:3]]
            opens = [o for o in opens if o > t_et]
            if not opens or ets > opens[0] + pd.Timedelta(minutes=30):
                continue
            px_in = float(after["close"].iloc[0])
            spy_in_s = spy[spy.index <= ets]
            if spy_in_s.empty:
                spy_in_s = spy[spy.index >= ets]
            spy_in = float(spy_in_s["close"].iloc[-1] if (spy.index <= ets).any() else spy_in_s["close"].iloc[0])
            ext = (ets.hour, ets.minute) < (9, 30) or ets.hour >= 16
            # 主出场：入场后的下一个常规时段收盘
            entry_day = pd.Timestamp(ets.date())
            in_rth_before_close = not ext or (ets.hour, ets.minute) < (9, 30)
            ex_days = cal[cal >= entry_day] if in_rth_before_close else cal[cal > entry_day]
            if not len(ex_days):
                continue
            d1 = ex_days[0]
            px_out, spy_out = _regular_close(bars, d1), _regular_close(spy, d1)
            d2 = ex_days[1] if len(ex_days) > 1 else None
            px_out2 = _regular_close(bars, d2) if d2 is not None else None
            spy_out2 = _regular_close(spy, d2) if d2 is not None else None
            a30 = bars[bars.index >= ets + pd.Timedelta(minutes=30)]
            s30 = spy[spy.index >= ets + pd.Timedelta(minutes=30)]
            cost = (COST_EXT if ext else COST_RTH) + COST_HEDGE
            dirn = 1.0 if e.direction > 0 else -1.0
            hedged = lambda a, b, c, d_: dirn * ((a / b - 1) - (c / d_ - 1)) - cost
            rows.append({
                "id": e.id, "ticker": e.ticker, "t": e.t, "entry": ets, "direction": int(dirn),
                "event_type": e.event_type, "magnitude": e.magnitude, "ext_entry": ext,
                "latency_min": (ets - t_et).total_seconds() / 60,
                "r_close": hedged(px_out, px_in, spy_out, spy_in) if px_out and spy_out else np.nan,
                "r_30m": hedged(float(a30["close"].iloc[0]), px_in, float(s30["close"].iloc[0]), spy_in)
                if len(a30) and len(s30) and (a30.index[0] - ets) < pd.Timedelta(minutes=45) else np.nan,
                "r_day2": hedged(px_out2, px_in, spy_out2, spy_in) if px_out2 and spy_out2 else np.nan,
                "exit_day": d1,
            })
    return pd.DataFrame(rows)


def stats(df: pd.DataFrame, col: str) -> dict:
    x = df.dropna(subset=[col])
    if x.empty:
        return {"事件数": 0}
    day = x.groupby(x["exit_day"])[col].mean()
    # 按交易日聚类的 t 值：用每日平均事件收益的 t 值
    t_cl = float(day.mean() / day.std() * np.sqrt(len(day))) if len(day) > 2 and day.std() > 0 else np.nan
    cal = trading_days()
    full = day.reindex(cal[(cal >= day.index.min()) & (cal <= day.index.max())]).fillna(0.0)
    return {"事件数": int(len(x)), "均值(bp)": float(x[col].mean() * 1e4), "中位数(bp)": float(x[col].median() * 1e4),
            "胜率": float((x[col] > 0).mean()), "t(按日聚类)": t_cl, "有事件的天数": int(len(day)),
            "组合年化": M.cagr(full), "组合夏普": M.sharpe(full), "组合回撤": M.max_drawdown(full)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    ev = events()
    log.info("事件 %d 个（B 段 %d 个）", len(ev), int((ev["t"] >= pd.Timestamp(B_START, tz="UTC")).sum()))
    if mode == "fetch":
        fetch(ev)
        return
    res = evaluate_events(ev)
    storage.save(res, "fast_react_events")
    b = res[res["t"] >= pd.Timestamp(B_START, tz="UTC")]
    a = res[(res["t"] >= pd.Timestamp(A_SEG[0], tz="UTC")) & (res["t"] < pd.Timestamp(B_START, tz="UTC"))]
    out = {"B段(决策)": {"主检验:到下一个收盘": stats(b, "r_close"), "辅助:30分钟": stats(b, "r_30m"),
                       "辅助:第2个收盘": stats(b, "r_day2")},
           "A段(参考)": {"主检验:到下一个收盘": stats(a, "r_close")},
           "B段按延迟": {"≤15分钟": stats(b[b["latency_min"] <= 15], "r_close"),
                      ">15分钟": stats(b[b["latency_min"] > 15], "r_close")},
           "B段按方向": {"做多": stats(b[b["direction"] > 0], "r_close"), "做空": stats(b[b["direction"] < 0], "r_close")}}
    main_ = out["B段(决策)"]["主检验:到下一个收盘"]
    passed = bool(main_.get("均值(bp)", 0) > 0 and (main_.get("t(按日聚类)") or 0) > 2.24 and (main_.get("组合夏普") or 0) > 1)
    out["结论"] = "通过" if passed else "未通过"
    print(json.dumps(out, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)))
    d = ROOT / "reports" / "fast_react"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
