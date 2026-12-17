"""日线行情下载（当前用 Yahoo；拿到 Alpaca Key 后可切换/交叉验证）。

存储格式（长表）：date, ticker, open, high, low, close, volume, close_raw, dollar_volume
- open/high/low/close：拆股+分红复权，用于计算收益
- close_raw：还原拆股后的真实成交价，用于"股价 > $5"这类过滤
- dollar_volume：当日成交额（美元）

注意：目前每次全量重下（几分钟）。因为新分红会改变全部历史复权价，增量更新容易出错；
实盘阶段再做"增量 + 复权因子校验"。
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import yfinance as yf

from quant.data import storage

log = logging.getLogger(__name__)


def _one(raw: pd.DataFrame, t: str) -> pd.DataFrame | None:
    if t not in raw.columns.get_level_values(0):
        return None
    d = raw[t].dropna(subset=["Close"])
    if d.empty:
        return None
    # 剔除坏行：任一价格非正（Yahoo 偶尔会出现开盘价为 0 的残缺记录）
    d = d[(d[["Open", "High", "Low", "Close", "Adj Close"]] > 0).all(axis=1)]
    if d.empty:
        return None
    adj = d["Adj Close"] / d["Close"]
    splits = d.get("Stock Splits", pd.Series(0.0, index=d.index)).replace(0, 1.0).fillna(1.0)
    # 某天之后发生的所有拆股的累积倍数（不含当天之前），用来还原真实价格
    future_split = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out = pd.DataFrame({
        "date": d.index.tz_localize(None) if d.index.tz is not None else d.index,
        "ticker": t,
        "open": d["Open"] * adj,
        "high": d["High"] * adj,
        "low": d["Low"] * adj,
        "close": d["Adj Close"],
        "volume": d["Volume"].astype("float64"),
        "close_raw": d["Close"] * future_split,
        "dollar_volume": d["Close"] * d["Volume"],
    })
    return out.reset_index(drop=True)


def download(tickers: list[str], start: str, chunk: int = 80, pause: float = 1.0) -> tuple[pd.DataFrame, list[str]]:
    frames, missing = [], []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                raw = yf.download(batch, start=start, auto_adjust=False, actions=True, group_by="ticker",
                                  threads=True, progress=False)
                break
            except Exception as e:  # 网络抖动重试
                log.warning("下载失败（第 %d 次）：%s", attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        else:
            missing += batch
            continue
        if not isinstance(raw.columns, pd.MultiIndex):  # 只有一只票时 yfinance 不分层
            raw = pd.concat({batch[0]: raw}, axis=1)
        for t in batch:
            one = _one(raw, t)
            (frames.append(one) if one is not None else missing.append(t))
        if len(tickers) > 1:
            log.info("行情进度 %d/%d", min(i + chunk, len(tickers)), len(tickers))
        time.sleep(pause)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df = df.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"]).reset_index(drop=True)
        df[["open", "high", "low", "close", "close_raw", "dollar_volume"]] = \
            df[["open", "high", "low", "close", "close_raw", "dollar_volume"]].astype("float64")
    return df, missing


def download_single(tickers: list[str], start: str, pause: float = 1.2, passes: int = 2,
                    cooldown: float = 30.0) -> dict[str, pd.DataFrame]:
    """逐只下载（批量请求容易被 Yahoo 限流、返回残缺数据）。

    第一轮拿不到的，冷却 cooldown 秒后再试一轮（限流通常是暂时的；真退市的再试也没有）。
    返回 {ticker: 数据}，只包含拿到数据的。
    """
    got: dict[str, pd.DataFrame] = {}
    todo = list(dict.fromkeys(tickers))
    for p in range(passes):
        if p:
            log.info("第 %d 轮重试 %d 只，先冷却 %.0f 秒", p + 1, len(todo), cooldown)
            time.sleep(cooldown)
        failed = []
        for i, t in enumerate(todo):
            df, _ = download([t], start, chunk=1, pause=0.0)
            if df.empty:
                failed.append(t)
            else:
                got[t] = df
            if (i + 1) % 25 == 0:
                log.info("逐只下载 %d/%d（本轮失败 %d）", i + 1, len(todo), len(failed))
            time.sleep(pause)
        todo = failed
        if not todo:
            break
    return got


def build_stocks(tickers: list[str], start: str) -> pd.DataFrame:
    """批量下载 + 修复（逐只补下、剔除代码被他人复用的行情、剔除残桩），见 quant/data/repair.py。"""
    from quant.data import repair

    df, missing = download(tickers, start)
    log.info("批量下载：%d 只有数据，%d 只缺失；开始修复", df["ticker"].nunique() if len(df) else 0, len(missing))
    return repair.run(df)


def build_etfs(tickers: list[str], start: str) -> pd.DataFrame:
    df, missing = download(tickers, start)
    if missing:
        log.warning("ETF/指数缺失：%s", missing)
        if storage.exists("prices_etfs"):
            # 下载失败的品种保留原有数据，避免一次网络故障把整张表覆盖成残缺版本（实盘每天都会刷新）
            old = storage.load("prices_etfs")
            keep = old[old["ticker"].isin(missing)]
            if len(keep):
                log.warning("保留 %d 只下载失败品种的旧数据：%s", keep["ticker"].nunique(), sorted(keep["ticker"].unique()))
                df = pd.concat([df, keep], ignore_index=True)
        if "SPY" in missing and (df.empty or "SPY" not in set(df["ticker"])):
            raise RuntimeError("SPY 下载失败且没有旧数据：交易日历无法确定，中止，不写文件")
    storage.save(df, "prices_etfs")
    return df


def wide(df: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """长表转宽表：日期 × 股票。"""
    return df.pivot(index="date", columns="ticker", values=field).sort_index()


def returns(df: pd.DataFrame) -> pd.DataFrame:
    px = wide(df, "close")
    return np.log(px).diff()
