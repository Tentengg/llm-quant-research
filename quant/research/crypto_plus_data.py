"""crypto_plus 数据：非价格信号（全部免费、无需注册），以及数据可得性/历史长度检查。

来源与历史长度（2026-12-04 实测）：
- Bitfinex 公共接口 USD 保证金借贷利率（fUSD 融资日 K 线，trade:1D:fUSD:a30:p2:p30 = 2–30 天期聚合）：2016-07-31 起。
  这是杠杆多头借美元的价格——2016–2019 年 BTC 保证金交易的主要场所，可作为"永续合约资金费率"的长历史替代。
- Bitfinex 保证金多/空仓位规模（stats1 pos.size:1m）：2016-11-06 起，仅 1 分钟粒度（日度要拼几百次请求），只做前向假设。
- CoinMetrics Community API（日频）：BTC MVRV（CapMVRVCur，2010-07 起）、活跃地址（2009 起）、交易所流入/流出/余额（2011-04 起，
  但交易所地址归属是事后回填的，不是时点数据 → 只做诊断，不进策略）、USDT 供应（SplyCur，2014-10 起）、USDC 供应（2018-08 起）。
- alternative.me 恐惧贪婪指数：2018-02-01 起（开发期只有 23 个月 → 只做前向假设）。
- 永续合约资金费率：BitMEX（2016 起）无法访问（HTTP 403），且其官网显示已于 2026-09-23 停止交易 → 无法用于实盘；
  Binance / Bybit 合约接口被地理封锁（451/403）；Deribit BTC-PERPETUAL 公共接口可用但历史从 2019 年起（见 deribit_start()）
  → 都不能在 ≤2019 数据上开发，只做前向假设。

存储：data/crypto_plus_raw/ 下缓存原始 JSON；整理后的日度信号表 storage.save(df, "signals_crypto_plus")（长表 date, name, value）。

    uv run python -m quant.research.crypto_plus_data build
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from urllib.error import HTTPError, URLError

import pandas as pd

from quant.config import ROOT, data_dir
from quant.data import storage

NAME = "signals_crypto_plus"
RAW = data_dir() / "crypto_plus_raw"
OUT = ROOT / "reports" / "research_crypto_plus"
UA = {"User-Agent": "research-client"}
CM = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_METRICS = {
    "btc": ["PriceUSD", "CapMVRVCur", "AdrActCnt", "SplyExNtv", "FlowInExNtv", "FlowOutExNtv", "HashRate"],
    "eth": ["PriceUSD", "CapMVRVCur", "AdrActCnt"],
    "usdt": ["SplyCur"],
    "usdc": ["SplyCur"],
}
BFX = "https://api-pub.bitfinex.com/v2/candles/trade:1D:{key}/hist?limit=10000&sort=1&start={start}"


def _get_json(url: str, tries: int = 5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except (HTTPError, URLError, TimeoutError) as e:  # noqa: PERF203
            if isinstance(e, HTTPError) and e.code in (400, 401, 403, 404, 451):
                raise
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def coinmetrics(asset: str) -> pd.DataFrame:
    f = RAW / f"cm_{asset}.json"
    if not f.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        rows, url = [], (f"{CM}?assets={asset}&metrics={','.join(CM_METRICS[asset])}&frequency=1d"
                         f"&start_time=2009-01-01&page_size=10000")
        while url:
            j = _get_json(url)
            rows += j.get("data", [])
            url = j.get("next_page_url")
            time.sleep(0.7)
        f.write_text(json.dumps(rows))
    df = pd.DataFrame(json.loads(f.read_text()))
    df["date"] = pd.to_datetime(df["time"].str[:10])
    df = df.drop(columns=["asset", "time"]).set_index("date").apply(pd.to_numeric, errors="coerce")
    return df.add_prefix(f"{asset}_")


def bitfinex_funding(key: str = "fUSD:a30:p2:p30") -> pd.DataFrame:
    """Bitfinex 融资日 K 线：[MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]，利率为每日利率（0.0003 = 0.03%/天）。"""
    f = RAW / f"bfx_{key.replace(':', '_')}.json"
    if not f.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        rows, start = [], 1356998400000  # 2013-01-01
        while True:
            j = _get_json(BFX.format(key=key, start=start))
            if not j:
                break
            rows += j
            if len(j) < 10000:
                break
            start = j[-1][0] + 86_400_000
            time.sleep(1.0)
        f.write_text(json.dumps(rows))
    rows = json.loads(f.read_text())
    df = pd.DataFrame(rows, columns=["mts", "open", "close", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["mts"], unit="ms").dt.normalize()
    return df.drop(columns="mts").drop_duplicates("date").set_index("date").sort_index()


def fear_greed() -> pd.Series:
    f = RAW / "fng.json"
    if not f.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(_get_json("https://api.alternative.me/fng/?limit=0&format=json")))
    d = json.loads(f.read_text())["data"]
    s = pd.Series({pd.Timestamp(int(x["timestamp"]), unit="s").normalize(): float(x["value"]) for x in d})
    return s.sort_index().rename("fng")


def deribit_start() -> str:
    """Deribit BTC-PERPETUAL 资金费率历史的最早可得日期（按月二分查找，只取每月 1 日 2 小时窗口是否有数据）。"""
    months = pd.date_range("2018-06-01", "2020-06-01", freq="MS")

    def has(m: pd.Timestamp) -> bool:
        t = int(m.timestamp() * 1000)
        j = _get_json("https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name=BTC-PERPETUAL"
                      f"&start_timestamp={t}&end_timestamp={t + 7_200_000}")
        return bool(j.get("result"))
    lo, hi = 0, len(months) - 1
    if not has(months[hi]):
        return "无数据"
    while lo < hi:
        mid = (lo + hi) // 2
        if has(months[mid]):
            hi = mid
        else:
            lo = mid + 1
        time.sleep(0.3)
    return str(months[lo].date())


def binance_funding_start() -> str:
    """data.binance.vision 上 BTCUSDT 永续资金费率月度文件的最早月份（公共 S3 列表，无需密钥）。"""
    import re
    url = ("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix="
           "data/futures/um/monthly/fundingRate/BTCUSDT/&delimiter=/")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            keys = re.findall(r"BTCUSDT-fundingRate-(\d{4}-\d{2})\.zip<", r.read().decode())
        return min(keys) if keys else "无数据"
    except (HTTPError, URLError) as e:
        return f"不可用（{type(e).__name__}）"


def build() -> pd.DataFrame:
    cm = pd.concat([coinmetrics(a) for a in CM_METRICS], axis=1).sort_index()
    bfx = bitfinex_funding()
    fng = fear_greed()
    wide = pd.concat([cm, bfx.add_prefix("bfx_fusd_"), fng], axis=1).sort_index()
    long = wide.stack().rename("value").reset_index()
    long.columns = ["date", "name", "value"]
    storage.save(long, NAME)
    info = {"历史起点": {c: str(wide[c].first_valid_index().date()) for c in wide.columns if wide[c].notna().any()},
            "历史终点": {c: str(wide[c].last_valid_index().date()) for c in wide.columns if wide[c].notna().any()}}
    info["Deribit BTC-PERPETUAL 资金费率起点"] = deribit_start()
    info["Binance BTCUSDT 永续资金费率起点(data.binance.vision)"] = binance_funding_start()
    info["BitMEX"] = "api 与 public 数据桶在本地均 HTTP 403（CloudFront 按国家封锁）；官网显示 2026-09-23 已停止交易"
    info["Binance/Bybit 合约 REST"] = "HTTP 451 / 403（地理封锁）"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_sources.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return long


def load(end=None) -> pd.DataFrame:
    """日历日 × 信号名 宽表（end 之后直接截掉）。"""
    df = storage.load(NAME)
    w = df.pivot(index="date", columns="name", values="value").sort_index()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))
    if end is not None:
        w = w.loc[:pd.Timestamp(end)]
    return w


if __name__ == "__main__":
    {"build": build}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
