"""空头仓位方向的数据下载（全部来自 FINRA 免费公开 CDN，无需注册）。

1) 空头仓位（Equity Short Interest，每半月）：https://cdn.finra.org/equity/otcmarket/biweekly/shrtYYYYMMDD.csv
   免费历史从 2017-12-29 结算日开始（含交易所上市股票；更早的 CDN 文件 403、Query API 也查不到）。
2) 每日卖空成交量（Reg SHO daily short sale volume，场外 TRF 口径，**不是**空头仓位）：
   https://cdn.finra.org/equity/regsho/daily/{FNSQ,FNYX,FNRA,FNQC}shvolYYYYMMDD.txt，从 2009-08 开始。

    uv run python -m quant.research.short_interest_data si 2017-12-01 2019-12-31
    uv run python -m quant.research.short_interest_data shvol 2009-08-01 2019-12-31

代码映射：FINRA 用当时的代码（FB、BRK.B、BRK/B），面板用当前 Yahoo 代码（META、BRK-B），
统一用 quant.data.universe.map_symbol(代码, 日期) 换成当前代码（与成分区间构建用同一套映射）。
"""
from __future__ import annotations

import csv
import io
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from quant.config import ROOT
from quant.data import storage
from quant.data.universe import map_symbol

RAW = ROOT / "data" / "short_interest_raw"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
SI_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
SV_URL = "https://cdn.finra.org/equity/regsho/daily/{m}shvol{d}.txt"
SV_MARKETS = ["FNSQ", "FNYX", "FNRA", "FNQC"]
LISTED = {"NYSE", "NNM", "NAS", "NCM", "SC", "AMEX", "ARCA", "BZX", "IEX", "NGM", "NMS"}


def _get(url: str) -> bytes | None:
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
    return None


SPECIAL = {"BFB": "BF-B", "BRKB": "BRK-B", "BFA": "BF-A", "BRKA": "BRK-A"}   # 空头仓位文件里 B 类股不带分隔符


def norm_symbol(s: str, date) -> str:
    s = str(s).strip()
    s = SPECIAL.get(s, s).replace(".", "-").replace("/", "-")
    return map_symbol(s, date)


def universe_tickers() -> set[str]:
    return set(storage.load("sp500_intervals")["ticker"])


# ---------------------------------------------------------------- 空头仓位
def _si_candidates(start: str, end: str) -> list[pd.Timestamp]:
    """结算日只可能是每月 15 日（或之前几天）和月末（或之前几天）。"""
    out = []
    for d in pd.date_range(start, end):
        if 10 <= d.day <= 15 or d.day >= 25:
            out.append(d)
    return out


def download_si(start: str, end: str) -> pd.DataFrame:
    folder = RAW / "si"
    folder.mkdir(parents=True, exist_ok=True)

    def one(d: pd.Timestamp):
        f = folder / f"shrt{d:%Y%m%d}.csv"
        if f.exists():
            return f
        b = _get(SI_URL.format(d=f"{d:%Y%m%d}"))
        if b is None:
            return None
        df = pd.read_csv(io.BytesIO(b), sep="|", dtype=str, quoting=csv.QUOTE_NONE)
        df = df[df["marketClassCode"].isin(LISTED)]          # 只留交易所上市证券，缩小体积
        df.to_csv(f, sep="|", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
        return f

    with ThreadPoolExecutor(8) as ex:
        files = [f for f in ex.map(one, _si_candidates(start, end)) if f is not None]
    uni = universe_tickers()
    rows = []
    for f in sorted(set(files)):
        df = pd.read_csv(f, sep="|", dtype=str, quoting=csv.QUOTE_NONE, escapechar="\\")
        sd = pd.Timestamp(df["settlementDate"].iloc[0])
        df["ticker"] = [norm_symbol(s, sd) for s in df["symbolCode"]]
        df = df[df["ticker"].isin(uni)]
        rows.append(pd.DataFrame({
            "settle": sd, "ticker": df["ticker"], "symbol": df["symbolCode"], "market": df["marketClassCode"],
            "si": pd.to_numeric(df["currentShortPositionQuantity"], errors="coerce"),
            "adv": pd.to_numeric(df["averageDailyVolumeQuantity"], errors="coerce"),
            "dtc": pd.to_numeric(df["daysToCoverQuantity"], errors="coerce")}))
    out = pd.concat(rows, ignore_index=True)
    # 同一当前代码映射到多个 FINRA 代码时，保留 adv 最大的一条
    out = out.sort_values("adv").drop_duplicates(["settle", "ticker"], keep="last").sort_values(["settle", "ticker"])
    storage.save(out.reset_index(drop=True), "short_interest_finra")
    print(f"空头仓位：{out['settle'].nunique()} 个结算日 {out['settle'].min().date()} – {out['settle'].max().date()}，"
          f"{len(out)} 行，{out['ticker'].nunique()} 只")
    return out


# ---------------------------------------------------------------- 每日卖空成交量
def download_shvol(start: str, end: str) -> pd.DataFrame:
    folder = RAW / "shvol"
    folder.mkdir(parents=True, exist_ok=True)
    uni = universe_tickers()
    days = pd.bdate_range(start, end)

    def one(d: pd.Timestamp):
        f = folder / f"{d:%Y%m%d}.parquet"
        if f.exists():
            return f
        parts = []
        for m in SV_MARKETS:
            b = _get(SV_URL.format(m=m, d=f"{d:%Y%m%d}"))
            if not b or len(b) < 200:
                continue
            try:
                df = pd.read_csv(io.BytesIO(b), sep="|", dtype={"Symbol": str}, quoting=csv.QUOTE_NONE)
                df = df[pd.to_numeric(df["Date"], errors="coerce").notna()]   # 去掉文件尾行
                df["ShortVolume"] = pd.to_numeric(df["ShortVolume"], errors="coerce")
                df["TotalVolume"] = pd.to_numeric(df["TotalVolume"], errors="coerce")
            except Exception as e:                                            # 个别文件格式异常：跳过并记录
                print(f"跳过 {m} {d:%Y%m%d}: {e!r}", flush=True)
                continue
            parts.append(df[["Symbol", "ShortVolume", "TotalVolume"]])
        if not parts:
            return None
        df = pd.concat(parts)
        df["ticker"] = [norm_symbol(s, d) for s in df["Symbol"]]
        df = df[df["ticker"].isin(uni)]
        g = df.groupby("ticker")[["ShortVolume", "TotalVolume"]].sum().reset_index()
        g.insert(0, "date", d)
        g.to_parquet(f, index=False)
        return f

    with ThreadPoolExecutor(12) as ex:
        files = [f for f in ex.map(one, days) if f is not None]
    out = pd.concat([pd.read_parquet(f) for f in sorted(files)], ignore_index=True)
    out.columns = ["date", "ticker", "short_vol", "total_vol"]
    storage.save(out, "short_interest_shvol")
    print(f"卖空成交量：{out['date'].nunique()} 天 {out['date'].min().date()} – {out['date'].max().date()}，{len(out)} 行")
    return out


if __name__ == "__main__":
    kind, s, e = sys.argv[1], sys.argv[2], sys.argv[3]
    {"si": download_si, "shvol": download_shvol}[kind](s, e)
