"""冷门结果被高估（favorite-longshot bias）检验，按 reports/kalshi/prereg_flb.md 执行。

  uv run python -m kalshi.flb            # 只跑设计段：校准表 + 24 个单元格 + 入选规则
  uv run python -m kalshi.flb --holdout  # 留出段（只允许跑一次，会写锁文件）
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from kalshi.fees import per_contract_fee
from kalshi.fetch import DATA, load_candles, select_markets

REPORT = Path(__file__).resolve().parents[1] / "reports" / "kalshi"
REPORT.mkdir(parents=True, exist_ok=True)

BINS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.9901]
LABELS = [f"{a:.2f}-{min(b, 0.99):.2f}" for a, b in zip(BINS[:-1], BINS[1:])]
MAX_SPREAD = 0.05
ORDER_SIZE = 10
MIN_MARKETS = 100
T_MIN = 2.0
ECON = {"Economics"}


def _to_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


def load_markets() -> pd.DataFrame:
    m = select_markets(pd.read_parquet(DATA / "markets.parquet"))
    s = pd.read_parquet(DATA / "series.parquet")[["series_ticker", "category", "fee_multiplier"]]
    m = m.merge(s, on="series_ticker", how="left")
    m["close_dt"] = _to_ts(m.close_time)
    m["settle_dt"] = _to_ts(m.settlement_ts.fillna(m.close_time))
    m["y"] = (m.result == "yes").astype(float)
    m["group"] = np.where(m.category.isin(ECON), "econ", "politics_world")
    return m


def split_cutoff(m: pd.DataFrame) -> pd.Timestamp:
    """入选市场关闭时间第 60 百分位，取最近的季度边界（事先登记的机械规则）。"""
    q = m.close_dt.quantile(0.60)
    starts = pd.date_range(q - pd.Timedelta(days=200), q + pd.Timedelta(days=200), freq="QS", tz="UTC")
    return min(starts, key=lambda t: abs(t - q))


def build_obs(m: pd.DataFrame) -> pd.DataFrame:
    c = load_candles()
    c = c.merge(m[["ticker", "event_ticker", "series_ticker", "category", "group", "fee_multiplier",
                   "close_dt", "settle_dt", "y", "volume"]].rename(columns={"volume": "mkt_volume"}),
                on="ticker", how="inner")
    c["t"] = pd.to_datetime(c.end_ts, unit="s", utc=True)
    c = c[c.t <= c.close_dt]
    c = c.dropna(subset=["bid_close", "ask_close"])
    c = c[(c.bid_close >= 0.01) & (c.ask_close <= 0.99) & (c.bid_close < c.ask_close)
          & (c.ask_close - c.bid_close <= MAX_SPREAD + 1e-9)]
    c["hold_days"] = (c.settle_dt - c.t).dt.total_seconds() / 86400
    yes = c.assign(side="YES", p=c.ask_close, win=c.y)
    no = c.assign(side="NO", p=1 - c.bid_close, win=1 - c.y)
    b = pd.concat([yes, no], ignore_index=True)
    b["fee"] = per_contract_fee(b.p.values, ORDER_SIZE, multiplier=b.fee_multiplier.fillna(1).values)
    b["gross"] = b.win - b.p
    b["net"] = b.gross - b.fee
    b["ret"] = b.net / b.p
    b["bucket"] = pd.cut(b.p, BINS, labels=LABELS, right=False)
    return b


def cluster_mean(x: np.ndarray, g: np.ndarray) -> tuple[float, float, int]:
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan), np.nan, n
    mu = x.mean()
    df = pd.DataFrame({"e": x - mu, "g": g}).groupby("g").e.sum()
    G = len(df)
    if G < 2:
        return float(mu), np.nan, n
    var = (df ** 2).sum() / n ** 2 * G / (G - 1)
    return float(mu), float(mu / np.sqrt(var)) if var > 0 else np.nan, n


AGG = "first"   # 版本 1.2：first = 首次进入即买入（主口径）；trade = 每天买一张（稳健性）；mean = 版本 1 的市场内平均（有前视偏差，仅作对照）

_RENAME = {"hold_days": "hold", "mkt_volume": "vol", "volume": "day_vol", "event_ticker": "event"}


def market_level(b: pd.DataFrame, keys=("bucket", "side"), agg: str | None = None) -> pd.DataFrame:
    agg = agg or AGG
    keys = list(keys)
    cols = keys + ["ticker", "t", "net", "gross", "ret", "p", "fee", "hold_days", "mkt_volume", "volume",
                   "event_ticker", "group", "close_dt"]
    if agg == "trade":
        return b[cols].rename(columns=_RENAME).reset_index(drop=True)
    if agg == "first":
        d = b.sort_values(["t", "side"], kind="stable")[cols]
        return d.drop_duplicates(keys + ["ticker"], keep="first").rename(columns=_RENAME).reset_index(drop=True)
    return (b.groupby(keys + ["ticker"], observed=True)
             .agg(net=("net", "mean"), gross=("gross", "mean"), ret=("ret", "mean"), p=("p", "mean"),
                  fee=("fee", "mean"), hold=("hold_days", "median"), vol=("mkt_volume", "first"),
                  day_vol=("volume", "median"), event=("event_ticker", "first"), group=("group", "first"),
                  close_dt=("close_dt", "first"))
             .reset_index())


def cell_table(b: pd.DataFrame) -> pd.DataFrame:
    ml = market_level(b)
    rows = []
    for (bk, sd), d in ml.groupby(["bucket", "side"], observed=True):
        mu, t, n = cluster_mean(d.net.values, d.event.values)
        rows.append({"bucket": bk, "side": sd, "markets": n, "events": d.event.nunique(),
                     "avg_price": d.p.mean(), "gross": d.gross.mean(), "fee": d.fee.mean(),
                     "net": mu, "t": t, "ret_per_$": d.ret.mean(), "hold_days_med": d.hold.median(),
                     "day_vol_med": d.day_vol.median(), "mkt_vol_med": d.vol.median()})
    return pd.DataFrame(rows)


def calibration(b: pd.DataFrame) -> pd.DataFrame:
    yes = b[b.side == "YES"].copy()
    # 中间价 = (ask + bid)/2；YES 行里 p=ask，bid = 1 - NO 行的 p，这里直接从原始列重建
    yes["mid"] = (yes.ask_close + yes.bid_close) / 2
    yes["mbin"] = pd.cut(yes.mid, np.arange(0, 1.0001, 0.1), right=False)
    ml = (yes.sort_values("t").drop_duplicates(["mbin", "ticker"], keep="first")
            [["mbin", "ticker", "mid", "y", "event_ticker"]].rename(columns={"event_ticker": "event"}))
    out = []
    for k, d in ml.groupby("mbin", observed=True):
        mu, t, n = cluster_mean((d.y - d.mid).values, d.event.values)
        out.append({"mid_bin": str(k), "markets": n, "avg_mid": d.mid.mean(), "yes_freq": d.y.mean(),
                    "freq_minus_mid": mu, "t": t})
    return pd.DataFrame(out)


def strategy_stats(b: pd.DataFrame, cells: list[tuple[str, str]], label: str, agg: str | None = None) -> dict:
    cs = set(cells)
    sel = b[[k in cs for k in zip(b.bucket.astype(str), b.side)]]
    if sel.empty:
        return {"label": label, "markets": 0}
    ml = market_level(sel, keys=(), agg=agg)
    res = {"label": label}
    for name, d in [("all", ml), ("econ", ml[ml.group == "econ"]),
                    ("politics_world", ml[ml.group == "politics_world"])]:
        mu, t, n = cluster_mean(d.net.values, d.event.values) if len(d) else (np.nan, np.nan, 0)
        res[name] = {"markets": n, "net_per_contract": mu, "t": t,
                     "ret_per_$": float(d.ret.mean()) if len(d) else np.nan,
                     "hold_days_med": float(d.hold.median()) if len(d) else np.nan}
    return res


def by_year(b: pd.DataFrame, cells) -> pd.DataFrame:
    cs = set(cells)
    sel = b[[k in cs for k in zip(b.bucket.astype(str), b.side)]].copy()
    ml = market_level(sel, keys=())
    ml["year"] = ml.close_dt.dt.year
    rows = []
    for (yr, gp), d in ml.groupby(["year", "group"]):
        mu, t, n = cluster_mean(d.net.values, d.event.values)
        rows.append({"year": yr, "group": gp, "markets": n, "net": mu, "t": t})
    return pd.DataFrame(rows)


# 版本 1.2 登记的次要假设（在留出段之前确定；只作参考，不改变主结论的采用标准）
SECONDARY: dict[str, list[tuple[str, str]]] = {
    "H2_cheap_YES_below_0.20": [("0.01-0.05", "YES"), ("0.05-0.10", "YES"), ("0.10-0.20", "YES")],
}


def design_tables(design: pd.DataFrame, agg: str, suffix: str) -> pd.DataFrame:
    global AGG
    old, AGG = AGG, agg
    try:
        cells = cell_table(design)
        cells.to_csv(REPORT / f"flb_design_cells{suffix}.csv", index=False)
        for g in ("econ", "politics_world"):
            cell_table(design[design.group == g]).to_csv(REPORT / f"flb_design_cells{suffix}_{g}.csv", index=False)
    finally:
        AGG = old
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220)

    m = load_markets()
    cut = split_cutoff(m)
    b = build_obs(m)
    design = b[b.close_dt < cut]
    hold = b[b.close_dt >= cut]
    info = {"cutoff": str(cut.date()), "markets_selected": int(len(m)),
            "design_markets_with_obs": int(design.ticker.nunique()),
            "holdout_markets_with_obs": int(hold.ticker.nunique()),
            "design_obs_days": int(len(design) // 2), "holdout_obs_days": int(len(hold) // 2)}
    print(json.dumps(info, ensure_ascii=False, indent=1))

    cal = calibration(design)
    cal.to_csv(REPORT / "flb_design_calibration.csv", index=False)
    cells = design_tables(design, "first", "")
    trade_cells = design_tables(design, "trade", "_trade")
    design_tables(design, "mean", "_v1mean")
    chosen = cells[(cells.net > 0) & (cells.t > T_MIN) & (cells.markets >= MIN_MARKETS)]
    chosen_cells = [(str(r.bucket), r.side) for r in chosen.itertuples()]
    print("\n设计段校准表（首次进入口径：中间价 vs 实际 YES 频率）\n", cal.round(4).to_string(index=False))
    print("\n设计段 24 个单元格（首次进入口径，每张净收益，美元）\n", cells.round(4).to_string(index=False))
    print("\n设计段 24 个单元格（每天买一张口径）\n",
          trade_cells[["bucket", "side", "markets", "events", "avg_price", "gross", "net", "t"]].round(4).to_string(index=False))
    print("\n入选单元格：", chosen_cells)

    out = {"info": info, "chosen_cells": chosen_cells, "secondary": {k: v for k, v in SECONDARY.items()}}
    out["design_strategy"] = {agg: strategy_stats(design, chosen_cells, "design", agg) for agg in ("first", "trade")}
    out["design_secondary"] = {k: {agg: strategy_stats(design, v, k, agg) for agg in ("first", "trade")}
                               for k, v in SECONDARY.items()}
    if chosen_cells:
        by_year(design, chosen_cells).to_csv(REPORT / "flb_design_by_year.csv", index=False)

    if a.holdout:
        lock = REPORT / "flb_holdout.lock"
        if lock.exists():
            raise SystemExit(f"留出段已经跑过一次（{lock.read_text()}），按登记不得重跑。")
        lock.write_text(datetime.now(timezone.utc).isoformat())
        out["holdout_strategy"] = {agg: strategy_stats(hold, chosen_cells, "holdout", agg) for agg in ("first", "trade")}
        out["holdout_secondary"] = {k: {agg: strategy_stats(hold, v, k, agg) for agg in ("first", "trade")}
                                    for k, v in SECONDARY.items()}
        hc = cell_table(hold)
        hc.to_csv(REPORT / "flb_holdout_cells.csv", index=False)
        calibration(hold).to_csv(REPORT / "flb_holdout_calibration.csv", index=False)
        for g in ("econ", "politics_world"):
            cell_table(hold[hold.group == g]).to_csv(REPORT / f"flb_holdout_cells_{g}.csv", index=False)
        print("\n留出段 24 个单元格（首次进入口径）\n", hc.round(4).to_string(index=False))
    print("\n策略汇总\n", json.dumps(out, ensure_ascii=False, indent=1, default=float))
    (REPORT / ("flb_results_holdout.json" if a.holdout else "flb_results_design.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
