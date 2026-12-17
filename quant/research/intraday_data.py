"""指数 ETF（SPY/QQQ/IWM）分钟线下载与缓存（Alpaca 历史行情，SIP，原始价格不复权）。

    uv run python -m quant.research.intraday_data 2016 2026     # 按年下载到 data/intraday_bars/<year>.parquet

只保留常规时段（美东 9:30–16:00，按分钟线开始时间 < 16:00）的分钟线。时间戳统一转成美东（无时区）。
"""
from __future__ import annotations

import logging
import sys
import time

import pandas as pd

from quant.config import data_dir, env

log = logging.getLogger(__name__)
NY = "America/New_York"
SYMS = ["SPY", "QQQ", "IWM"]


def bars_dir():
    d = data_dir() / "intraday_bars"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _client():
    from alpaca.data.historical import StockHistoricalDataClient
    key, sec = env("ALPACA_API_KEY"), env("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise RuntimeError("缺少 ALPACA_API_KEY / ALPACA_SECRET_KEY")
    return StockHistoricalDataClient(key, sec)


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """df: 列 symbol, timestamp(UTC 或带时区)。返回美东常规时段分钟线，timestamp 为美东 naive。"""
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY).dt.tz_localize(None)
    out = df.assign(timestamp=ts)
    mins = ts.dt.hour * 60 + ts.dt.minute
    return out[(mins >= 9 * 60 + 30) & (mins < 16 * 60)].reset_index(drop=True)


def fetch_year(year: int, feed: str = "sip") -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    c = _client()
    start = pd.Timestamp(f"{year}-01-01", tz=NY)
    end = min(pd.Timestamp(f"{year + 1}-01-01", tz=NY), pd.Timestamp.now(tz=NY) - pd.Timedelta(minutes=20))
    frames = []
    for sym in SYMS:
        for attempt in range(5):
            try:
                df = c.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols=[sym], timeframe=TimeFrame.Minute, start=start.tz_convert("UTC").to_pydatetime(),
                    end=end.tz_convert("UTC").to_pydatetime(), adjustment=Adjustment.RAW,
                    feed=DataFeed.SIP if feed == "sip" else DataFeed.IEX)).df
                frames.append(df.reset_index())
                break
            except Exception as e:  # noqa: BLE001
                log.warning("%s %d 下载失败（%s），重试", sym, year, str(e)[:100])
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"{sym} {year} 下载失败")
    out = pd.concat(frames, ignore_index=True)[["symbol", "timestamp", "open", "high", "low", "close", "volume"]]
    return regular_session(out)


def ensure(years) -> None:
    for y in years:
        path = bars_dir() / f"{y}.parquet"
        if path.exists() and y < pd.Timestamp.now().year:
            continue
        df = fetch_year(y)
        df.to_parquet(path, index=False)
        log.info("%d: %d 行", y, len(df))


def load(start_year: int, end_year: int) -> pd.DataFrame:
    """读缓存的分钟线（美东 naive 时间戳）。"""
    parts = [pd.read_parquet(bars_dir() / f"{y}.parquet") for y in range(start_year, end_year + 1)
             if (bars_dir() / f"{y}.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a, b = int(sys.argv[1]), int(sys.argv[2])
    ensure(range(a, b + 1))
