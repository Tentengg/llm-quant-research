"""crypto_trend 数据：BTC/ETH 等主流币日线（UTC 00:00 收盘），多来源交叉核对。

来源（全部免费、无需注册）：
- yfinance：BTC-USD 2014-09-17 起；ETH-USD 等仅 2017-11-09 起（Yahoo 的 CoinMarketCap 数据从这天开始）。
- CoinMetrics Community API（PriceUSD，UTC 00:00 参考价）：BTC 2010 起、ETH 2015-08-08 起，用来补 ETH 2015-08 – 2017-11。
- Alpaca 加密历史行情（CryptoHistoricalDataClient，无需密钥）：用于近期价格交叉核对。
- Alpaca 资产清单（TradingClient.get_all_assets，需要密钥，从 .env 读取，绝不打印）。

存储：storage.save(df, "prices_crypto_trend")，长表 date, ticker, close, source。
日期 = UTC 日期，close = 该日 UTC 24:00（即次日 00:00）附近的收盘价（Yahoo 与 CoinMetrics 的口径，见 check()）。

    uv run python -m quant.research.crypto_trend_data build
    uv run python -m quant.research.crypto_trend_data check
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from quant.config import ROOT, data_dir
from quant.data import storage

NAME = "prices_crypto_trend"
RAW = data_dir() / "crypto_trend_raw"
OUT = ROOT / "reports" / "research_crypto_trend"
# 2019 年以前已存在、今天仍在 Alpaca 上（见 alpaca_assets()）的大币；以 BTC/ETH 为主，其它只做稳健性
COINS = ["BTC", "ETH", "LTC", "XRP", "BCH"]
CM_URL = ("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets={a}&metrics=PriceUSD"
          "&frequency=1d&page_size=10000&start_time=2010-01-01")


def _load_env() -> None:
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def alpaca_assets() -> list[str]:
    """Alpaca 上可交易的加密货币清单（只返回代码，不输出任何密钥）。"""
    _load_env()
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetClass
    from alpaca.trading.requests import GetAssetsRequest
    cli = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"],
                        paper=os.environ.get("ALPACA_PAPER", "true").lower() != "false")
    assets = cli.get_all_assets(GetAssetsRequest(asset_class=AssetClass.CRYPTO))
    return sorted(a.symbol for a in assets if a.tradable and str(a.status).lower().endswith("active"))


def _yahoo(sym: str) -> pd.Series:
    import yfinance as yf
    d = yf.download(f"{sym}-USD", start="2010-01-01", auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    s = d["Close"].dropna()
    s = s[s > 0]
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s.rename(sym)


def _coinmetrics(sym: str) -> pd.Series:
    f = RAW / f"cm_{sym.lower()}.json"
    if not f.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        rows, url = [], CM_URL.format(a=sym.lower())
        while url:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}),
                                        timeout=60) as r:
                j = json.load(r)
            rows += j.get("data", [])
            url = j.get("next_page_url")
            time.sleep(0.5)
        f.write_text(json.dumps(rows))
    rows = json.loads(f.read_text())
    s = pd.Series({pd.Timestamp(x["time"]).tz_localize(None).normalize(): float(x["PriceUSD"])
                   for x in rows if x.get("PriceUSD")})
    # 实测：CoinMetrics 日频时间戳 D 的 PriceUSD 与 Yahoo D 日收盘（D 日 24:00 UTC）对齐最好
    # （≤2019 重叠期：同日对齐价格偏差中位数 0.3%、日收益相关 0.99；错开一天相关≈0），故不平移
    return s.sort_index().rename(sym)


def alpaca_bars(sym: str, start: str = "2015-01-01") -> pd.Series:
    """Alpaca 日线收盘（UTC 日界），无需密钥。"""
    from alpaca.data.historical import CryptoHistoricalDataClient
    from alpaca.data.requests import CryptoBarsRequest
    from alpaca.data.timeframe import TimeFrame
    cli = CryptoHistoricalDataClient()
    df = cli.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=f"{sym}/USD", timeframe=TimeFrame.Day,
                                               start=pd.Timestamp(start, tz="UTC"))).df
    if df.empty:
        return pd.Series(dtype=float, name=sym)
    df = df.reset_index()
    s = pd.Series(df["close"].to_numpy(), index=pd.DatetimeIndex(df["timestamp"]).tz_convert("UTC").tz_localize(None))
    return s.rename(sym)


def build() -> pd.DataFrame:
    frames, info = [], {}
    for c in COINS:
        y = _yahoo(c)
        src = pd.Series("yahoo", index=y.index)
        s = y
        if c in ("BTC", "ETH"):
            cm = _coinmetrics(c)
            # 用 CoinMetrics 补 Yahoo 起点之前的历史（BTC 只从 2014-01 起补，避免早期极低流动性的数据）
            lo = pd.Timestamp("2014-01-01") if c == "BTC" else pd.Timestamp("2015-08-08")
            pre = cm[(cm.index < y.index.min()) & (cm.index >= lo)]
            s = pd.concat([pre, y]).sort_index()
            src = pd.concat([pd.Series("coinmetrics", index=pre.index), src]).sort_index()
            ov = pd.concat([y, cm], axis=1, keys=["y", "cm"], sort=True).dropna()
            ov = ov.loc[:"2019-12-31"]
            info[c] = {"CoinMetrics 起点": str(cm.index.min().date()), "Yahoo 起点": str(y.index.min().date()),
                       "重叠期日收益相关(≤2019)": round(float(ov.pct_change().corr().iloc[0, 1]), 4),
                       "重叠期价格偏差中位数(≤2019)": round(float((ov["y"] / ov["cm"] - 1).abs().median()), 4)}
        else:
            info[c] = {"Yahoo 起点": str(y.index.min().date())}
        frames.append(pd.DataFrame({"date": s.index, "ticker": c, "close": s.to_numpy(), "source": src.to_numpy()}))
    df = pd.concat(frames, ignore_index=True)
    storage.save(df, NAME)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return df


def load(end=None) -> pd.DataFrame:
    """日历日 × 币 的收盘价宽表（end 之后的数据直接截掉）。"""
    df = storage.load(NAME)
    w = df.pivot(index="date", columns="ticker", values="close").sort_index()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))
    if end is not None:
        w = w.loc[:pd.Timestamp(end)]
    return w


def check() -> dict:
    """与 Alpaca 历史行情交叉核对，并查 Alpaca 可交易清单。只输出统计量，不碰任何密钥内容。"""
    out = {}
    try:
        tradable = alpaca_assets()
        out["Alpaca 可交易加密货币数量"] = len(tradable)
        out["Alpaca 清单"] = tradable
        out["研究币种是否可交易"] = {c: f"{c}/USD" in tradable for c in COINS}
    except Exception as e:  # noqa: BLE001
        out["Alpaca 清单"] = f"查询失败：{type(e).__name__}"
    w = load()
    for c in COINS:
        a = alpaca_bars(c)
        if a.empty:
            out[c] = "Alpaca 无数据"
            continue
        # Alpaca 日线时间戳是 UTC 日开始（00:00），收盘 = 当日 24:00；与 Yahoo 同日对齐，同时试 ±1 天找最佳对齐
        best = None
        for lag in (-1, 0, 1):
            aa = a.copy()
            aa.index = aa.index.normalize() + pd.Timedelta(days=lag)
            j = pd.concat([w[c], aa], axis=1, keys=["y", "a"], sort=True).dropna()
            dev = float((j["y"] / j["a"] - 1).abs().median())
            if best is None or dev < best[1]:
                best = (lag, dev, j)
        lag, dev, j = best
        out[c] = {"Alpaca 起点": str(a.index.min().date()), "最佳日期对齐(天)": lag, "重叠天数": len(j),
                  "价格偏差中位数": round(dev, 5), "价格偏差 95 分位": round(float((j["y"] / j["a"] - 1).abs().quantile(.95)), 5),
                  "日收益相关": round(float(j.pct_change().corr().iloc[0, 1]), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "Alpaca 清单"}, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
