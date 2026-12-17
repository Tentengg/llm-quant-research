"""fear_contra 数据：新闻 / 地缘 / 政策不确定性日度指数 + 标普 500 全收益 + 杠杆 ETF + T-bill。

来源（全部免费、无需注册、无付费接口）：
- 地缘政治风险 GPR 日度（Caldara & Iacoviello, AER 2022）：
  https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta （1985-01-01 起；GPRD / GPRD_ACT / GPRD_THREAT）
- 经济政策不确定性 EPU 日度（Baker, Bloom & Davis, QJE 2016）：
  https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv （1985-01-01 起，每日更新）
- 旧金山联储每日新闻情绪（Buckman, Shapiro, Sudhof & Wilson）：
  https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx （1980-01-01 起，约每周更新；
  单位是"文章层面回归的日固定效应"，2021-04 起底层数据换成 Factiva → 整段历史都会被重估，见 load() 注释）
- FRED VXOCLS / VIXCLS（公开 CSV；本机经常连不上，连不上就跳过并在 data_build.json 记录）
- Yahoo（经 quant.data.prices.download，只读使用）：^GSPC、^SP500TR（1988 起）、VFINX（1980 起，含分红）、
  SPY、SSO、UPRO、^NDX、QQQ、QLD、TQQQ、^VIX
- T-bill：项目 macro_raw 里的 FRED DGS3MO（3 个月国债，1981-09 起；只读，复制一份到 fear_contra_rf）

存储（不碰其他方向的表）：
- prices_extra_fear_contra：Yahoo 长表
- fear_contra_indices：长表 (date, series, value)，date = 观测日期（不是发布日期，发布滞后在信号模块处理）
- fear_contra_rf：(date, DGS3MO)
- 原始下载文件另存 data/fear_contra_raw/<下载日>/，因为这些指数会被修订、重估。

    uv run python -m quant.research.fear_contra_data build
"""
from __future__ import annotations

import io
import json
import logging
import re
import sys
import time
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from quant.config import ROOT, data_dir
from quant.data import storage

PX_NAME = "prices_extra_fear_contra"
IDX_NAME = "fear_contra_indices"
RF_NAME = "fear_contra_rf"
OUT = ROOT / "reports" / "research_fear_contra"
UA = {"User-Agent": "Mozilla/5.0 (quant research script)"}

URLS = {
    "GPR": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta",
    "EPU": "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
    "NEWS": "https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx",
}
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_IDS = ["VXOCLS", "VIXCLS"]
TICKERS = ["^GSPC", "^SP500TR", "VFINX", "SPY", "SSO", "UPRO", "^NDX", "QQQ", "QLD", "TQQQ", "^VIX"]


# ----------------------------------------------------------------------------- 解析
def _get(url: str, timeout: float = 90.0, tries: int = 3) -> bytes:
    err = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as e:  # 网络抖动重试
            err = e
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"下载失败 {url}: {err}")


def parse_gpr(content: bytes) -> pd.DataFrame:
    g = pd.read_stata(io.BytesIO(content))
    g["date"] = pd.to_datetime(g["date"]).dt.normalize()
    out = []
    for c in ["GPRD", "GPRD_ACT", "GPRD_THREAT"]:
        out.append(pd.DataFrame({"date": g["date"], "series": c, "value": pd.to_numeric(g[c], errors="coerce")}))
    return pd.concat(out, ignore_index=True).dropna()


def parse_epu(content: bytes) -> pd.DataFrame:
    e = pd.read_csv(io.BytesIO(content))
    d = pd.to_datetime(dict(year=e["year"], month=e["month"], day=e["day"]))
    return pd.DataFrame({"date": d, "series": "EPU", "value": pd.to_numeric(e["daily_policy_index"], errors="coerce")}).dropna()


_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def xlsx_rows(content: bytes, sheet: str) -> list[dict]:
    """不依赖 openpyxl 的最小 xlsx 读取：返回 [{列字母: 文本}]（共享字符串已展开）。"""
    z = zipfile.ZipFile(io.BytesIO(content))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = next(s.get(_RNS + "id") for s in wb.iter(_NS + "sheet") if s.get("name") == sheet)
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = next(r.get("Target") for r in rels if r.get("Id") == rid).lstrip("/")
    target = target if target.startswith("xl/") else "xl/" + target
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_NS + "si"):
            shared.append("".join(t.text or "" for t in si.iter(_NS + "t")))
    rows = []
    for row in ET.fromstring(z.read(target)).iter(_NS + "row"):
        vals = {}
        for c in row.iter(_NS + "c"):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v = c.find(_NS + "v")
            if c.get("t") == "s":
                vals[col] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                vals[col] = "".join(x.text or "" for x in c.iter(_NS + "t"))
            else:
                vals[col] = None if v is None else v.text
        rows.append(vals)
    return rows


def parse_news(content: bytes) -> pd.DataFrame:
    rows = xlsx_rows(content, "Data")
    hdr = rows[0]
    assert str(hdr.get("A", "")).lower().startswith("date") and "sentiment" in str(hdr.get("B", "")).lower(), hdr
    recs = []
    for r in rows[1:]:
        a, b = r.get("A"), r.get("B")
        if a is None or b is None:
            continue
        try:
            d = pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(a))   # Excel 序列日期
        except ValueError:
            d = pd.Timestamp(a)
        recs.append((d.normalize(), float(b)))
    df = pd.DataFrame(recs, columns=["date", "value"])
    df["series"] = "NEWS_SENT"
    return df[["date", "series", "value"]]


def parse_fred(content: bytes, sid: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content))
    df.columns = ["date", "value"]
    return pd.DataFrame({"date": pd.to_datetime(df["date"]), "series": sid,
                         "value": pd.to_numeric(df["value"], errors="coerce")}).dropna()


# ----------------------------------------------------------------------------- 构建
def build() -> dict:
    from quant.data.prices import download
    logging.basicConfig(level=logging.INFO)
    stamp = pd.Timestamp.now().strftime("%Y%m%d")
    raw_dir = data_dir() / "fear_contra_raw" / stamp
    raw_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {"下载时间": pd.Timestamp.now().isoformat(timespec="seconds"), "来源": dict(URLS), "指数": {}, "FRED": {}}

    frames = []
    parsers = {"GPR": (parse_gpr, "gpr_daily.dta"), "EPU": (parse_epu, "epu_daily.csv"), "NEWS": (parse_news, "news_sentiment.xlsx")}
    for k, (fn, fname) in parsers.items():
        content = _get(URLS[k])
        (raw_dir / fname).write_bytes(content)
        df = fn(content)
        frames.append(df)
    for sid in FRED_IDS:
        try:
            content = _get(FRED_CSV.format(sid=sid), timeout=45, tries=2)
            (raw_dir / f"fred_{sid}.csv").write_bytes(content)
            frames.append(parse_fred(content, sid))
            info["FRED"][sid] = "成功"
        except Exception as e:
            info["FRED"][sid] = f"失败（{str(e)[:120]}）"
    idx = pd.concat(frames, ignore_index=True).sort_values(["series", "date"])
    idx = idx.drop_duplicates(["series", "date"], keep="last").reset_index(drop=True)
    storage.save(idx, IDX_NAME)
    for s, g in idx.groupby("series"):
        info["指数"][s] = {"起": str(g["date"].min().date()), "止": str(g["date"].max().date()), "条数": int(len(g))}

    px, missing = download(TICKERS, "1980-01-01", chunk=6, pause=1.0)
    if missing:
        raise RuntimeError(f"Yahoo 下载缺失：{missing}")
    storage.save(px, PX_NAME)
    cov = px.groupby("ticker")["date"].agg(["min", "max", "count"])
    info["行情"] = {t: {"起": str(r["min"].date()), "止": str(r["max"].date()), "天数": int(r["count"])} for t, r in cov.iterrows()}

    m = storage.load("macro_raw")
    tb = m[m["series"] == "DGS3MO"][["date", "value"]].rename(columns={"value": "DGS3MO"})
    tb["date"] = pd.to_datetime(tb["date"])
    storage.save(tb.sort_values("date").reset_index(drop=True), RF_NAME)
    info["T-bill"] = {"来源": "macro_raw DGS3MO（FRED 3 个月国债收益率）", "起": str(tb["date"].min().date()),
                      "止": str(tb["date"].max().date())}
    info["原始文件目录"] = str(raw_dir.relative_to(ROOT)) if raw_dir.is_relative_to(ROOT) else str(raw_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return info


# ----------------------------------------------------------------------------- 读取（先截断）
def load(end) -> dict:
    """返回 {close: Yahoo 复权收盘宽表（交易日历 = ^GSPC 交易日）, idx: {序列: 观测日期索引的 Series}, tb: T-bill 年化 %}。
    所有输入先截断到 ≤ end（按观测日期），之后的任何计算都看不到 end 以后的数据。

    时点注意：这些指数是"今天下载的版本"（EPU 有报纸库变动、GPR 2021 年改版、新闻情绪 2021 年换 Factiva 并整段重估），
    不是当年实时发布的数值。信号只用尺度无关的滚动变换（过去窗口内的分位数、短/长均值比较），
    并加发布滞后（信号模块的 lag 参数），以减轻但不能完全消除这种前视。"""
    end = pd.Timestamp(end)
    px = storage.load(PX_NAME)
    px = px[px["date"] <= end]
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    cal = close["^GSPC"].dropna().index
    close = close.reindex(cal)
    ix = storage.load(IDX_NAME)
    ix = ix[ix["date"] <= end]
    idx = {s: g.set_index("date")["value"].sort_index().rename(s) for s, g in ix.groupby("series")}
    tb = storage.load(RF_NAME).set_index("date")["DGS3MO"].sort_index()
    tb = tb[tb.index <= end]
    return {"close": close, "idx": idx, "tb": tb}


if __name__ == "__main__":
    {"build": build}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
