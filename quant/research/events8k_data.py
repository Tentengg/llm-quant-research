"""SEC EDGAR 申报清单下载（方向名 events8k）：submissions API → data/sec_filings.parquet。

    uv run python -m quant.research.events8k_data

数据源：https://data.sec.gov/submissions/CIK##########.json（每家公司最近约 1000 条申报），
更早的申报分页在 filings.files 列出的附加 JSON 里，这里一并下载，覆盖 2009–2022。

礼貌下载（SEC fair access）：两次请求间隔 ≥ 0.25 秒（≤ 4 次/秒，低于 10 次/秒上限和本项目 5 次/秒的约定），
429 / 5xx / 网络错误时退避重试。请求头的联系方式只通过 quant.data.fundamentals._get 读取（不打印、不写盘）。
原始 JSON 缓存到 data/sec_raw/，重复运行不会重复请求。

研究纪律：submissions API 只能返回"截至今天"的完整清单（原始缓存里不可避免地含 2023 以后的申报），
写出的 data/sec_filings.parquet 只保留 filing_date ≤ 2022-12-31 的行，2023 以后的申报不进入任何计算。

时点：acceptanceDateTime 是 UTC（已核对：AAPL 16:30 美东发布的财报 8-K，夏令时显示 20:30Z、冬令时 21:30Z）。
这里换算成美东时间（America/New_York，自动处理夏令时），acceptance_ts 存为不带时区的美东本地时间。
build() 结束时打印 2.02 财报 8-K 的接收时刻（美东）分布作为核对：应集中在 16–17 点和 6–9 点。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from quant.config import data_dir
from quant.data import storage

NAME = "sec_filings"
SUB_URL = "https://data.sec.gov/submissions/{name}"
KEEP_FROM = pd.Timestamp("2008-06-01")     # 留出 2009 年之前一点，用于"近期申报次数"类特征
KEEP_TO = pd.Timestamp("2022-12-31")       # 研究期末，2023 以后的申报一律丢弃
MIN_INTERVAL = 0.25
COLS = ["ticker", "cik", "form", "accession", "filing_date", "acceptance_ts", "items"]

_last = [0.0]


def raw_dir() -> Path:
    d = data_dir() / "sec_raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch_json(name: str, tries: int = 6) -> dict | None:
    """带缓存、限速、退避的 GET。404 返回 None（并缓存为空标记）。"""
    p = raw_dir() / name
    if p.exists():
        txt = p.read_text()
        return json.loads(txt) if txt.strip() else None
    from quant.data.fundamentals import _get   # 只读复用：内部带 User-Agent 与 429/5xx 退避

    wait = 2.0
    for _ in range(tries):
        dt = time.time() - _last[0]
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        _last[0] = time.time()
        try:
            r = _get(SUB_URL.format(name=name))
        except Exception as e:  # 网络错误
            print(f"  {name}: 网络错误 {type(e).__name__}，{wait:.0f}s 后重试")
            time.sleep(wait)
            wait *= 2
            continue
        if r.status_code == 200:
            p.write_text(r.text)
            return r.json()
        if r.status_code == 404:
            p.write_text("")
            return None
        print(f"  {name}: HTTP {r.status_code}，{wait:.0f}s 后重试")
        time.sleep(wait)
        wait *= 2
    return None


def _table(block: dict) -> pd.DataFrame:
    keys = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    n = len(block.get("accessionNumber", []))
    data = {k: block.get(k, [""] * n) for k in keys}
    return pd.DataFrame(data)


def to_eastern(s: pd.Series) -> pd.Series:
    """EDGAR 的 UTC 时间戳 → 不带时区的美东本地时间。"""
    ts = pd.to_datetime(s.astype(str).str.slice(0, 19), errors="coerce", utc=True)
    return ts.dt.tz_convert("America/New_York").dt.tz_localize(None)


def parse_company(sub: dict, extra: list[dict]) -> pd.DataFrame:
    """把一家公司的 submissions 主文件 + 分页文件拼成长表（未截断日期）。"""
    parts = [_table(sub.get("filings", {}).get("recent", {}))] + [_table(e) for e in extra]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("accessionNumber")
    out = pd.DataFrame({
        "form": df["form"].astype(str),
        "accession": df["accessionNumber"].astype(str),
        "filing_date": pd.to_datetime(df["filingDate"], errors="coerce"),
        "acceptance_ts": to_eastern(df["acceptanceDateTime"]),
        "items": df["items"].fillna("").astype(str),
    })
    return out


def fetch_company(cik: int) -> pd.DataFrame:
    sub = _fetch_json(f"CIK{cik:010d}.json")
    if sub is None:
        return pd.DataFrame(columns=COLS[2:])
    extra = []
    for f in sub.get("filings", {}).get("files", []):
        # 只下载与 2008-06 – 2022 有交集的分页
        if pd.Timestamp(f.get("filingTo", "2100-01-01")) < KEEP_FROM:
            continue
        if pd.Timestamp(f.get("filingFrom", "1900-01-01")) > KEEP_TO:
            continue
        e = _fetch_json(f["name"])
        if e is not None:
            extra.append(e)
    return parse_company(sub, extra)


def build(tickers: list[str] | None = None) -> pd.DataFrame:
    from quant.data.fundamentals import cik_map

    if tickers is None:
        tickers = sorted(storage.load("prices_stocks")["ticker"].unique())
    cmap = cik_map()
    frames, no_cik = [], []
    by_cik: dict[int, pd.DataFrame] = {}
    for i, t in enumerate(tickers, 1):
        cik = cmap.get(t)
        if cik is None:
            no_cik.append(t)
            continue
        if cik not in by_cik:
            by_cik[cik] = fetch_company(cik)
        df = by_cik[cik].copy()
        df.insert(0, "cik", cik)
        df.insert(0, "ticker", t)
        frames.append(df)
        if i % 50 == 0:
            print(f"  进度 {i}/{len(tickers)}")
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["filing_date"] >= KEEP_FROM) & (out["filing_date"] <= KEEP_TO)]
    out = out[COLS].sort_values(["ticker", "acceptance_ts"]).reset_index(drop=True)
    storage.save(out, NAME)
    print(f"写出 {len(out):,} 条申报，{out['ticker'].nunique()} 只股票；无 CIK：{len(no_cik)} 只 {no_cik[:30]}")
    e = out[(out["form"] == "8-K") & out["items"].str.contains("2.02")]
    print("2.02 财报 8-K 接收时刻（小时）分布：",
          e["acceptance_ts"].dt.hour.value_counts(normalize=True).sort_index().round(3).to_dict())
    return out


if __name__ == "__main__":
    build()
