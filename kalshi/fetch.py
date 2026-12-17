"""拉取并缓存 Kalshi 已结算市场数据到 data/kalshi/。

用法（在项目根目录）：
  uv run python -m kalshi.fetch series            # 全部系列元数据（含手续费类型）
  uv run python -m kalshi.fetch markets           # 研究范围内各系列的已结算市场
  uv run python -m kalshi.fetch candles           # 每个入选市场的日 K 线（买一/卖一/成交价）
所有步骤可中断后重跑，已完成的部分会跳过。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from kalshi.api import Client

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kalshi"
DATA.mkdir(parents=True, exist_ok=True)

# 研究范围：经济数据 + 政治/选举 + 国际时事（战争、外交）。事先确定，不看结果。
CATEGORIES = ("Economics", "Politics", "Elections", "World")
# 进入 K 线下载的最低总成交量（合约数）。太小的市场没有可交易价格。
MIN_VOLUME = 5000.0  # 版本 1.1：由 1000 提高到 5000（见 prereg_flb.md）

MARKET_COLS = [
    "ticker", "event_ticker", "title", "subtitle", "yes_sub_title", "market_type",
    "strike_type", "floor_strike", "cap_strike", "open_time", "close_time",
    "settlement_ts", "expected_expiration_time", "can_close_early", "status", "result",
    "settlement_value_dollars", "expiration_value", "volume_fp", "open_interest_fp",
    "last_price_dollars", "price_level_structure",
]


def _ts(s: str | None) -> int | None:
    if not s:
        return None
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def cmd_series(c: Client) -> pd.DataFrame:
    d = c.get("/series")
    rows = []
    for x in d.get("series", []):
        rows.append({
            "series_ticker": x["ticker"], "title": x.get("title"), "category": x.get("category"),
            "frequency": x.get("frequency"), "fee_type": x.get("fee_type"),
            "fee_multiplier": float(x.get("fee_multiplier") or 0), "tags": json.dumps(x.get("tags")),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(DATA / "series.parquet", index=False)
    print(f"series: {len(df)} 个，保存到 {DATA/'series.parquet'}")
    return df


def cmd_markets(c: Client, workers: int = 4) -> None:
    series = pd.read_parquet(DATA / "series.parquet")
    series = series[series.category.isin(CATEGORIES)]
    out = DATA / "markets.parquet"
    prog = DATA / "markets_progress.json"
    done: set[str] = set(json.loads(prog.read_text())) if prog.exists() else set()
    frames = [pd.read_parquet(out)] if out.exists() else []
    todo = [s for s in series.series_ticker if s not in done]
    print(f"系列 {len(series)} 个，待拉取 {len(todo)} 个", flush=True)
    buf = []

    def one(s):
        try:
            return _one(s)
        except RuntimeError as e:
            print(f"  跳过 {s}: {e}", flush=True)
            return None, []

    def _one(s):
        rows = []
        for src, path, extra in (("historical", "/historical/markets", {}),
                                 ("live", "/markets", {"status": "settled"})):
            for m in c.paginate(path, "markets", {"series_ticker": s, "limit": 1000, **extra}):
                row = {k: m.get(k) for k in MARKET_COLS}
                row["series_ticker"] = s
                row["source"] = src
                rows.append(row)
        return s, rows

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (s, rows) in enumerate(ex.map(one, todo), 1):
            buf.extend(rows)
            if s is not None:
                done.add(s)
            if i % 200 == 0 or i == len(todo):
                if buf:
                    frames.append(pd.DataFrame(buf))
                    buf = []
                df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                if len(df):
                    df = df.drop_duplicates("ticker", keep="last")
                    for col in ("floor_strike", "cap_strike"):
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    df.to_parquet(out, index=False)
                    frames = [df]
                prog.write_text(json.dumps(sorted(done)))
                print(f"  {i}/{len(todo)} 系列，累计市场 {len(df)}，请求数 {c.n_requests}，429 次数 {c.n_429}", flush=True)


def select_markets(markets: pd.DataFrame) -> pd.DataFrame:
    m = markets.copy()
    m["volume"] = pd.to_numeric(m["volume_fp"], errors="coerce").fillna(0)
    m = m[(m.market_type == "binary") & m.result.isin(["yes", "no"]) & (m.volume >= MIN_VOLUME)]
    return m


def cmd_candles(c: Client, limit: int | None = None) -> None:
    markets = select_markets(pd.read_parquet(DATA / "markets.parquet"))
    cdir = DATA / "candles"
    cdir.mkdir(exist_ok=True)
    done: set[str] = set()
    for f in cdir.glob("part_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["ticker"]).ticker.unique())
    donef = cdir / "empty_tickers.json"
    empty: set[str] = set(json.loads(donef.read_text())) if donef.exists() else set()
    todo = markets[~markets.ticker.isin(done | empty)]
    if limit:
        todo = todo.head(limit)
    print(f"入选市场 {len(markets)}，待拉 K 线 {len(todo)}", flush=True)
    part = len(list(cdir.glob("part_*.parquet")))
    buf = []
    for i, r in enumerate(todo.itertuples(index=False), 1):
        start, end = _ts(r.open_time), _ts(r.close_time)
        if r.source == "historical":
            path = f"/historical/markets/{r.ticker}/candlesticks"
        else:
            path = f"/series/{r.series_ticker}/markets/{r.ticker}/candlesticks"
        rows = []
        # 日 K 线，每次最多取 ~4000 天
        d = c.get(path, {"start_ts": start, "end_ts": end + 86400, "period_interval": 1440})
        for k in d.get("candlesticks", []) or []:
            def g(side, f):
                # 历史接口字段名为 close/mean，实时接口为 close_dollars/mean_dollars
                d = k.get(side) or {}
                v = d.get(f, d.get(f + "_dollars"))
                return float(v) if v not in (None, "") else None
            rows.append({
                "ticker": r.ticker, "end_ts": k["end_period_ts"],
                "bid_close": g("yes_bid", "close"), "ask_close": g("yes_ask", "close"),
                "px_close": g("price", "close"), "px_mean": g("price", "mean"),
                "volume": float(k.get("volume") or k.get("volume_fp") or 0),
                "oi": float(k.get("open_interest") or k.get("open_interest_fp") or 0),
            })
        if rows:
            buf.extend(rows)
        else:
            empty.add(r.ticker)
        if i % 500 == 0 or i == len(todo):
            if buf:
                pd.DataFrame(buf).to_parquet(cdir / f"part_{part:04d}.parquet", index=False)
                part += 1
                buf = []
            donef.write_text(json.dumps(sorted(empty)))
            print(f"  {i}/{len(todo)}，请求数 {c.n_requests}", flush=True)


def load_candles() -> pd.DataFrame:
    fs = sorted((DATA / "candles").glob("part_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["series", "markets", "candles"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--rate", type=float, default=6.0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    c = Client(rate_per_sec=a.rate)
    if a.step == "series":
        cmd_series(c)
    elif a.step == "markets":
        cmd_markets(c, a.workers)
    else:
        cmd_candles(c, a.limit)


if __name__ == "__main__":
    main(sys.argv[1:])
