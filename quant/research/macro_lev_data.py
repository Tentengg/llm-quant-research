"""macro_lev 数据：FRED 宏观/利率、ALFRED 失业率实时版本、Shiller 股息率、Yahoo 指数与 ETF。

全部免费、无需 API Key：
- FRED  公开 CSV：https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SID>
- ALFRED 实时版本：https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=UNRATE,...&vintage_date=d1,...（每次最多 12 个版本）
  注意：FRED/ALFRED 现在会拦截浏览器样式的 User-Agent（请求挂起超时），这里用 python-requests 默认 UA。
- Shiller 月度数据 ie_data.xls（耶鲁，最后更新 2023-09；只用于 1988 年以前的股息率）
- Yahoo：^GSPC（1927 起，价格指数）、^SP500TR（1988 起，全收益）、^NDX、SPY、QQQ、SSO、UPRO、QLD、TQQQ、IEF、BIL

存储（只写本方向自己的表，不覆盖共享表）：
- prices_extra_macro_lev   Yahoo 长表
- macro_lev_fred_raw       FRED 长表（series, date, value）
- macro_lev_alfred_unrate  UNRATE 实时版本长表（vintage_date, obs_date, value），版本日 = 每月最后一个交易日
- macro_lev_shiller        Shiller 月度 P、D（date = 当月 1 日）

运行：
    uv run python -m quant.research.macro_lev_data yahoo
    uv run python -m quant.research.macro_lev_data fred
    uv run python -m quant.research.macro_lev_data alfred
    uv run --with xlrd python -m quant.research.macro_lev_data shiller /path/to/ie_data.xls
"""
from __future__ import annotations

import io
import logging
import sys
import time

import numpy as np
import pandas as pd
import requests

from quant.data import storage

log = logging.getLogger(__name__)

YAHOO_NAME = "prices_extra_macro_lev"
FRED_NAME = "macro_lev_fred_raw"
ALFRED_NAME = "macro_lev_alfred_unrate"
SHILLER_NAME = "macro_lev_shiller"

YAHOO_TICKERS = ["^GSPC", "^SP500TR", "^NDX", "SPY", "QQQ", "SSO", "UPRO", "QLD", "TQQQ", "IEF", "BIL"]
# TB3MS/DTB3：3 个月国库券；GS10/DGS10：10 年国债；BAA/AAA：穆迪公司债收益率（1919 起，市场数据不修订）；
# FEDFUNDS、CPIAUCNS、USREC 只做诊断/报告，不进信号。
FRED_SERIES = ["TB3MS", "DTB3", "GS10", "DGS10", "BAA", "AAA", "FEDFUNDS", "CPIAUCNS", "USREC", "UNRATE"]
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
ALFRED_CSV = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={ids}&vintage_date={vds}"
UA = {"User-Agent": "python-requests/2.32"}
ALFRED_FIRST = pd.Timestamp("1960-03-31")   # ALFRED 的 UNRATE 最早版本是 1960 年 3 月上旬


def _get(url: str, tries: int = 4) -> str:
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 200:
                return r.text
            log.warning("HTTP %s：%s", r.status_code, url[:120])
        except requests.RequestException as e:
            log.warning("请求失败（第 %d 次）：%s", k + 1, e)
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"下载失败：{url[:160]}")


# ---------------------------------------------------------------- Yahoo
def download_yahoo(start: str = "1927-01-01") -> pd.DataFrame:
    from quant.data.prices import download
    df, missing = download(YAHOO_TICKERS, start=start, chunk=20)
    if missing:
        raise RuntimeError(f"Yahoo 缺失：{missing}")
    storage.save(df, YAHOO_NAME)
    return df


def load_yahoo(end: str | None = None) -> pd.DataFrame:
    """日期 × 代码 的复权收盘价宽表（截断到 end）。"""
    df = storage.load(YAHOO_NAME)
    px = df.pivot(index="date", columns="ticker", values="close").sort_index()
    px.index = pd.DatetimeIndex(px.index)
    return px.loc[:end] if end else px


# ---------------------------------------------------------------- FRED
def fetch_fred(sid: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(_get(FRED_CSV.format(sid=sid))))
    df.columns = ["date", sid]
    s = pd.to_numeric(df[sid], errors="coerce")
    return pd.Series(s.values, index=pd.to_datetime(df["date"]), name=sid).dropna()


def download_fred() -> pd.DataFrame:
    frames = []
    for sid in FRED_SERIES:
        s = fetch_fred(sid)
        log.info("FRED %s：%d 条 %s – %s", sid, len(s), s.index.min().date(), s.index.max().date())
        frames.append(pd.DataFrame({"series": sid, "date": s.index, "value": s.values}))
        time.sleep(0.5)
    long = pd.concat(frames, ignore_index=True)
    storage.save(long, FRED_NAME)
    return long


def load_fred(end: str | None = None) -> dict[str, pd.Series]:
    df = storage.load(FRED_NAME)
    out = {}
    for sid, g in df.groupby("series"):
        s = pd.Series(g["value"].to_numpy(float), index=pd.DatetimeIndex(g["date"]), name=sid).sort_index()
        out[sid] = s.loc[:end] if end else s
    return out


# ---------------------------------------------------------------- ALFRED（UNRATE 实时版本）
def decision_dates(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """每个自然月的最后一个交易日。"""
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().to_numpy())


def download_alfred(vintage_dates: pd.DatetimeIndex, sid: str = "UNRATE", batch: int = 12) -> pd.DataFrame:
    vds = [d for d in pd.DatetimeIndex(vintage_dates) if d >= ALFRED_FIRST]
    frames = []
    for i in range(0, len(vds), batch):
        chunk = vds[i:i + batch]
        url = ALFRED_CSV.format(ids=",".join([sid] * len(chunk)), vds=",".join(d.strftime("%Y-%m-%d") for d in chunk))
        df = pd.read_csv(io.StringIO(_get(url)))
        df = df.rename(columns={df.columns[0]: "obs_date"})
        cols = [c for c in df.columns if c.startswith(sid + "_")]
        if len(cols) != len(chunk):
            raise RuntimeError(f"ALFRED 返回 {len(cols)} 个版本，期望 {len(chunk)}：{chunk[0].date()}…")
        long = df.melt(id_vars="obs_date", value_vars=cols, var_name="col", value_name="value")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long = long.dropna(subset=["value"])
        # 列名后缀 = 请求的 vintage_date（不是实际发布日），逐一核对
        mp = {c: pd.Timestamp(c.split("_")[-1]) for c in cols}
        if set(mp.values()) != set(chunk):
            raise RuntimeError(f"ALFRED 版本日不匹配：{sorted(mp.values())[:3]} vs {chunk[:3]}")
        long["vintage_date"] = long["col"].map(mp)
        long["obs_date"] = pd.to_datetime(long["obs_date"])
        frames.append(long[["vintage_date", "obs_date", "value"]])
        log.info("ALFRED %s 版本 %s – %s", sid, chunk[0].date(), chunk[-1].date())
        time.sleep(1.0)
    out = pd.concat(frames, ignore_index=True).sort_values(["vintage_date", "obs_date"]).reset_index(drop=True)
    storage.save(out, ALFRED_NAME)
    return out


def load_alfred(end: str | None = None) -> pd.DataFrame:
    """UNRATE 实时版本长表；截断：只保留 vintage_date ≤ end 的版本（版本内观测自然 ≤ 版本日）。"""
    df = storage.load(ALFRED_NAME)
    df["vintage_date"] = pd.to_datetime(df["vintage_date"])
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    if end:
        df = df[df["vintage_date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- Shiller
def parse_shiller(path: str) -> pd.DataFrame:
    """读取 ie_data.xls 的 Data 页：日期（1871.01 格式）、P（月均价）、D（年化股息）。需要 xlrd。"""
    raw = pd.read_excel(path, sheet_name="Data", header=None, engine="xlrd")
    hdr = next(i for i in range(30) if str(raw.iloc[i, 0]).strip() == "Date")
    body = raw.iloc[hdr + 1:, :3].copy()
    body.columns = ["date", "P", "D"]
    body = body[pd.to_numeric(body["date"], errors="coerce").notna()]
    d = pd.to_numeric(body["date"]).to_numpy()
    yr = np.floor(d).astype(int)
    mo = np.rint((d - yr) * 100).astype(int)
    mo = np.where(mo == 0, 10, mo)               # 1871.1 表示 10 月
    out = pd.DataFrame({"date": pd.to_datetime({"year": yr, "month": mo, "day": 1}),
                        "P": pd.to_numeric(body["P"], errors="coerce").to_numpy(),
                        "D": pd.to_numeric(body["D"], errors="coerce").to_numpy()}).dropna()
    storage.save(out, SHILLER_NAME)
    return out


def load_shiller() -> pd.DataFrame:
    df = storage.load(SHILLER_NAME)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "yahoo":
        download_yahoo()
    elif cmd == "fred":
        download_fred()
    elif cmd == "alfred":
        cal = load_yahoo()["^GSPC"].dropna().index
        cal = cal[cal <= pd.Timestamp("2026-11-30")]
        download_alfred(decision_dates(cal))
    elif cmd == "shiller":
        print(parse_shiller(sys.argv[2]).tail())
    else:
        raise SystemExit(__doc__)
