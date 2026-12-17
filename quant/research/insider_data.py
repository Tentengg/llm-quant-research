"""SEC Insider Transactions Data Sets（Form 3/4/5，按季度 zip，2006Q1 起）下载与解析。

只保留做研究需要的部分：非衍生交易表里代码 P（公开市场买入）和 S（公开市场卖出，用于识别"例行"内部人），
连同申报表（申报日、申报类型、发行人代码）和报告人表（身份、职务）。

    uv run python -m quant.research.insider_data      # 下载并解析所有季度，生成 insider_trades

请求头使用项目的 SEC User-Agent（从 .env 读取，绝不打印/记录），限速远低于 10 次/秒。
原始 zip 解析完即删除，只在 data/insider_raw/parsed/ 留每季度的精简 parquet。
"""
from __future__ import annotations

import io
import logging
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from quant.config import ROOT
from quant.data import storage

log = logging.getLogger(__name__)
RAW = ROOT / "data" / "insider_raw"
ZIPS = RAW / "zips"
PARSED = RAW / "parsed"
INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
NAME = "insider_trades"

SUB_COLS = ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DOCUMENT_TYPE", "ISSUERCIK",
            "ISSUERNAME", "ISSUERTRADINGSYMBOL"]
OWN_COLS = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]
TR_COLS = ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
           "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS", "DIRECT_INDIRECT_OWNERSHIP"]


def _headers() -> dict:
    from quant.data.fundamentals import user_agent
    return {"User-Agent": user_agent(), "Accept-Encoding": "gzip"}


def list_urls() -> list[str]:
    r = requests.get(INDEX_URL, headers=_headers(), timeout=60)
    r.raise_for_status()
    links = sorted(set(re.findall(r'href="([^"]*form345\.zip)"', r.text)),
                   key=lambda u: re.search(r"(\d{4}q\d)", u).group(1))
    return ["https://www.sec.gov" + u if u.startswith("/") else u for u in links]


def _read(zf: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    member = next(n for n in zf.namelist() if n.upper().endswith(name))
    with zf.open(member) as f:
        df = pd.read_csv(f, sep="\t", dtype=str, usecols=lambda c: c in cols, quoting=3,
                         on_bad_lines="skip", encoding="latin-1")
    return df


def parse_zip(content: bytes) -> pd.DataFrame:
    zf = zipfile.ZipFile(io.BytesIO(content))
    sub = _read(zf, "SUBMISSION.TSV", SUB_COLS)
    own = _read(zf, "REPORTINGOWNER.TSV", OWN_COLS)
    tr = _read(zf, "NONDERIV_TRANS.TSV", TR_COLS)
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    # 多名报告人：同一申报的报告人合并成一行（CIK 用 ; 连接，关系/职务也连接）
    own = own.fillna("")
    agg = own.groupby("ACCESSION_NUMBER").agg(
        owner_cik=("RPTOWNERCIK", lambda s: ";".join(sorted(set(s)))),
        owner_name=("RPTOWNERNAME", lambda s: ";".join(s)),
        relationship=("RPTOWNER_RELATIONSHIP", lambda s: ";".join(s)),
        title=("RPTOWNER_TITLE", lambda s: ";".join(s)),
        n_owners=("RPTOWNERCIK", "nunique")).reset_index()
    df = tr.merge(sub, on="ACCESSION_NUMBER", how="left").merge(agg, on="ACCESSION_NUMBER", how="left")
    df.columns = [c.lower() for c in df.columns]
    for c in ["filing_date", "trans_date", "period_of_report"]:
        df[c] = pd.to_datetime(df[c], format="%d-%b-%Y", errors="coerce")
    for c in ["trans_shares", "trans_pricepershare", "shrs_ownd_folwng_trans"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_all(urls: list[str] | None = None) -> None:
    ZIPS.mkdir(parents=True, exist_ok=True)
    PARSED.mkdir(parents=True, exist_ok=True)
    urls = urls or list_urls()
    for u in urls:
        q = re.search(r"(\d{4}q\d)", u).group(1)
        out = PARSED / f"{q}.parquet"
        if out.exists():
            continue
        for attempt in range(5):
            r = requests.get(u, headers=_headers(), timeout=300)
            if r.status_code == 200:
                break
            time.sleep(3 * (attempt + 1))
        r.raise_for_status()
        df = parse_zip(r.content)
        df["quarter"] = q
        df.to_parquet(out, index=False)
        print(f"{q}: {len(df)} 行 P/S（{len(r.content) / 1e6:.0f} MB）", flush=True)
        time.sleep(0.5)


def build() -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(PARSED.glob("*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    # 同一条交易可能在不同季度文件重复出现（按 accession + 交易序号去重）
    df = df.drop_duplicates(["accession_number", "nonderiv_trans_sk"])
    storage.save(df, NAME)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetch_all()
    d = build()
    print(len(d), d["filing_date"].min(), d["filing_date"].max())
