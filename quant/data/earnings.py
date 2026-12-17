"""历史财报公告：公布时间、预期 EPS、实际 EPS、超预期幅度（来源：Yahoo）。

用途：财报超预期后的价格漂移（PEAD），学术上在大盘股中也长期有效。
时点规则（保守）：第 d 天公布的财报，从第 d+1 个交易日收盘起才作为信号使用
（d+1 收盘时，无论盘前还是盘后公布的信息都已确定公开；信号在 d+2 开盘成交）。

    uv run python -m quant.data.earnings     # 下载/增量补全
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

from quant.data import storage

log = logging.getLogger(__name__)
NAME = "earnings"


def fetch_one(ticker: str, limit: int = 100) -> pd.DataFrame:
    df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.reset_index()
    ts = pd.to_datetime(df["Earnings Date"], utc=True).dt.tz_convert("America/New_York")
    out = pd.DataFrame({
        "ticker": ticker,
        "announce_ts": ts.dt.tz_localize(None),
        "announce_date": ts.dt.tz_localize(None).dt.normalize(),
        "eps_est": pd.to_numeric(df.get("EPS Estimate"), errors="coerce"),
        "eps_act": pd.to_numeric(df.get("Reported EPS"), errors="coerce"),
        "surprise_pct": pd.to_numeric(df.get("Surprise(%)"), errors="coerce"),
    })
    out = out.dropna(subset=["surprise_pct"])           # 未来的预告日期没有实际值
    return out.drop_duplicates(["ticker", "announce_date"], keep="first")


def build(tickers: list[str], pause: float = 0.6) -> pd.DataFrame:
    have = storage.load(NAME) if storage.exists(NAME) else pd.DataFrame(columns=["ticker"])
    done = set(have["ticker"].unique())
    frames, failed = [have], []
    todo = [t for t in tickers if t not in done]
    for i, t in enumerate(todo, 1):
        for attempt in range(3):
            try:
                df = fetch_one(t)
                if not df.empty:
                    frames.append(df)
                break
            except Exception as e:  # 限流时退避重试
                log.warning("%s 第 %d 次失败：%s", t, attempt + 1, e)
                time.sleep(10 * (attempt + 1))
        else:
            failed.append(t)
        time.sleep(pause)
        if i % 50 == 0:
            storage.save(pd.concat(frames, ignore_index=True), NAME)  # 阶段性保存，可断点续传
            log.info("财报进度 %d/%d", i, len(todo))
    out = pd.concat(frames, ignore_index=True)
    storage.save(out, NAME)
    log.info("财报数据：%d 只股票，%d 条公告；失败 %d 只", out["ticker"].nunique(), len(out), len(failed))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    tickers = sorted(storage.load("prices_stocks")["ticker"].unique())
    build(tickers)


if __name__ == "__main__":
    main()
