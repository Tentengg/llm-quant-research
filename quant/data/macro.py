"""FRED 宏观数据（无需 API Key，走公开 CSV 接口）。

关键：每个序列都按"发布滞后"整体后移，保证回测在某天只能看到当天已经公布的数据。
存两张表：
- macro_raw：原始观测（按观测日期）
- macro_pit：按"可获得日期"对齐到每个交易日并前向填充（point-in-time）
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from quant.config import settings
from quant.data import storage

log = logging.getLogger(__name__)
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
HEADERS: dict = {}   # 用 requests 默认 UA：2026-12 起 FRED 会把自定义/浏览器样式 UA 的请求挂起到超时


def fetch_series(sid: str) -> pd.Series:
    r = requests.get(FRED_CSV.format(sid=sid), headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", sid]
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df[sid], errors="coerce")  # FRED 用 "." 表示缺失
    return pd.Series(s.values, index=df["date"], name=sid).dropna()


def point_in_time(raw: dict[str, pd.Series], lags: dict[str, int], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """把每个序列按发布滞后后移，然后对齐到交易日历并前向填充。"""
    cols = {}
    for sid, s in raw.items():
        avail = s.copy()
        avail.index = avail.index + pd.Timedelta(days=lags.get(sid, 1))
        avail = avail[~avail.index.duplicated(keep="last")]
        cols[sid] = avail.reindex(avail.index.union(calendar)).ffill().reindex(calendar)
    return pd.DataFrame(cols, index=calendar)


def build(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    cfg = settings()["macro"]
    raw, lags = {}, {}
    for sid, meta in cfg.items():
        try:
            raw[sid] = fetch_series(sid)
            lags[sid] = int(meta["lag_days"])
            log.info("FRED %s：%d 条，最新 %s", sid, len(raw[sid]), raw[sid].index.max().date())
        except Exception as e:
            log.warning("FRED %s 下载失败：%s", sid, e)
    long = pd.concat([s.rename("value").to_frame().assign(series=k) for k, s in raw.items()])
    storage.save(long.rename_axis("date").reset_index(), "macro_raw")
    pit = point_in_time(raw, lags, calendar)
    storage.save(pit.rename_axis("date").reset_index(), "macro_pit")
    return pit
