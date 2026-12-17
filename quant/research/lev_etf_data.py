"""lev_etf 数据：标的指数全收益序列 + 合成杠杆 ETF + 真实杠杆 ETF 拼接。

来源（Yahoo，经 quant.data.prices.download；FRED 公开 CSV，经 quant.data.macro.fetch_series，只读使用）：
- 标普 500：^SP500TR（全收益指数，1988-01-04 起）；更早用 ^GSPC 价格指数 + 股息率近似（3.6%/年，
  取 1988 年 ^SP500TR 与 ^GSPC 的实测差）。只用收盘价（指数开盘价 2005 年前大多是陈旧值，不可用）。
- 纳指 100：QQQ 复权收盘（含分红，1999-03-10 起）；更早用 ^NDX 价格指数（不含股息，保守：低估约 0.3–0.5%/年）。
- 美国长期国债：TLT 复权收盘（2002-07-30 起）；更早用 Vanguard 长期国债基金 VUSTX（1986-05-19 起，净值）。
- 真实杠杆 ETF：UPRO（3× 标普，2009-06-25）、TQQQ（3× 纳指 100，2010-02-11）、TMF（3× 20 年+ 国债，2009-04-16）
  及 SPXL/SSO/QLD/UBT（仅作核对）。
- 无风险利率：FRED DFF（联邦基金有效利率，日度，1954 起）。

合成杠杆 ETF（每日重置）：r_L = L × r_标的 − (L−1) × (rf + 融资利差)/252 − 费率/252，
默认融资利差 0.5%/年、费率 0.95%/年（见 validate() 与真实 ETF 的核对）。
回测资产：真实 ETF 上市之后用真实 ETF 收益，之前用合成收益（按收益拼接）。

存储：storage.save(df, "prices_extra_lev_etf")（长表，Yahoo 原始下载）；storage.save(rf, "rf_extra_lev_etf")。

    uv run python -m quant.research.lev_etf_data build
    uv run python -m quant.research.lev_etf_data check      # 开发期核对（只用 ≤ 2019-12-31 的重叠期）
"""
from __future__ import annotations

import json
import logging
import sys

import numpy as np
import pandas as pd

from quant.config import ROOT
from quant.data import storage

NAME = "prices_extra_lev_etf"
RF_NAME = "rf_extra_lev_etf"
OUT = ROOT / "reports" / "research_lev_etf"
DEV_END = pd.Timestamp("2019-12-31")
HO_END = pd.Timestamp("2026-11-20")

TICKERS = ["^GSPC", "^SP500TR", "SPY", "^NDX", "QQQ", "VUSTX", "TLT", "IEF", "VFITX",
           "UPRO", "SPXL", "SSO", "TQQQ", "QLD", "TMF", "UBT", "^VIX", "BIL", "SGOV"]
GSPC_DIV_YIELD = 0.036          # 1988 年 ^SP500TR − ^GSPC 实测 3.64%/年，用于 1988 年以前
SPREAD = 0.005                  # 合成杠杆 ETF 融资利差（年化）
ER = 0.0095                     # 合成杠杆 ETF 费率（年化）
# 回测资产 → (标的指数, 杠杆, 真实 ETF 代码)
LEV_ASSETS = {"SPX3": ("SPX", 3, "UPRO"), "NDX3": ("NDX", 3, "TQQQ"), "UST3": ("UST", 3, "TMF"),
              "SPX2": ("SPX", 2, "SSO"), "NDX2": ("NDX", 2, "QLD")}
ONE_X = {"SPX1": "SPY", "NDX1": "QQQ", "UST1": "TLT"}     # 1× 实盘工具（UST1=TLT 用于防守腿）
CHECK_PAIRS = {"UPRO": ("SPX", 3), "SPXL": ("SPX", 3), "SSO": ("SPX", 2), "TQQQ": ("NDX", 3),
               "QLD": ("NDX", 2), "TMF": ("UST", 3), "UBT": ("UST", 2)}


# ----------------------------------------------------------------------------- 下载与读取
def build() -> dict:
    from quant.data.macro import fetch_series
    from quant.data.prices import download
    logging.basicConfig(level=logging.INFO)
    df, missing = download(TICKERS, "1980-01-01", chunk=10, pause=1.0)
    if missing:
        raise RuntimeError(f"下载缺失：{missing}")
    storage.save(df, NAME)
    dff, src = None, ""
    for _ in range(2):
        try:
            dff, src = fetch_series("DFF"), "FRED 公开 CSV"
            break
        except Exception as e:  # FRED 偶尔超时：退回项目已有的 macro_raw（同一 FRED 来源，只读）
            logging.warning("FRED DFF 下载失败：%s", e)
    if dff is None:
        m = storage.load("macro_raw")
        m = m[m["series"] == "DFF"]
        dff, src = pd.Series(m["value"].to_numpy(), index=pd.DatetimeIndex(m["date"]), name="DFF"), "macro_raw（FRED）"
    rf = dff.rename("DFF").rename_axis("date").reset_index()
    storage.save(rf, RF_NAME)
    cov = df.groupby("ticker")["date"].agg(["min", "max", "count"])
    info = {"下载时间": pd.Timestamp.now().isoformat(timespec="seconds"),
            "覆盖": {t: {"起": str(r["min"].date()), "止": str(r["max"].date()), "天数": int(r["count"])}
                   for t, r in cov.iterrows()},
            "DFF": {"来源": src, "起": str(dff.index.min().date()), "止": str(dff.index.max().date())}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(cov.to_string())
    return info


def load_raw(end) -> tuple[pd.DataFrame, pd.Series]:
    """Yahoo 复权收盘宽表（交易日历 = ^GSPC 的交易日）+ 年化 % 无风险利率（按日历前值填充、滞后 1 天）。
    所有输入先截断到 ≤ end，之后的任何计算都看不到 end 以后的数据。"""
    end = pd.Timestamp(end)
    df = storage.load(NAME)
    df = df[df["date"] <= end]
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    cal = close["^GSPC"].dropna().index
    close = close.reindex(cal)
    rf = storage.load(RF_NAME).set_index("date")["DFF"].sort_index()
    rf = rf[rf.index <= end]
    rf.index = rf.index + pd.Timedelta(days=1)          # 与 macro_pit 一致：观测次日才可用
    rf = rf.reindex(rf.index.union(cal)).ffill().reindex(cal)
    return close, rf.rename("rf_annual_pct")


# ----------------------------------------------------------------------------- 指数与合成杠杆
def _ret(s: pd.Series) -> pd.Series:
    return s.pct_change(fill_method=None)


def index_returns(close: pd.DataFrame) -> pd.DataFrame:
    """标的指数日收益（全收益口径，按优先级拼接）：SPX、NDX、UST。第一天及数据前为 NaN。"""
    out = {}
    gspc = _ret(close["^GSPC"]) + GSPC_DIV_YIELD / 252
    spx = _ret(close["^SP500TR"]) if "^SP500TR" in close else pd.Series(np.nan, index=close.index)
    out["SPX"] = spx.where(spx.notna(), gspc.where(close.index < pd.Timestamp("1988-01-05")))
    ndx = _ret(close["QQQ"]) if "QQQ" in close else pd.Series(np.nan, index=close.index)
    out["NDX"] = ndx.where(ndx.notna(), _ret(close["^NDX"]).where(close.index < pd.Timestamp("1999-03-11")))
    ust = _ret(close["TLT"]) if "TLT" in close else pd.Series(np.nan, index=close.index)
    out["UST"] = ust.where(ust.notna(), _ret(close["VUSTX"]).where(close.index < pd.Timestamp("2002-07-31")))
    return pd.DataFrame(out)


def synthetic_returns(r: pd.Series, rf_pct: pd.Series, lev: float, er: float = ER, spread: float = SPREAD) -> pd.Series:
    """每日重置杠杆 ETF 的合成日收益：L×r − (L−1)×(rf+利差)/252 − 费率/252。"""
    rf = rf_pct.reindex(r.index).ffill().fillna(0.0) / 100.0
    return lev * r - (lev - 1) * (rf + spread) / 252 - er / 252


def asset_returns(close: pd.DataFrame, rf_pct: pd.Series, er: float = ER, spread: float = SPREAD,
                  real: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回测资产日收益：SPX1/NDX1/UST1（1× 指数口径）、SPX3/NDX3/UST3/SPX2/NDX2（真实 ETF 上市后用真实收益，
    之前用合成）。返回 (收益, 来源标记 1=真实 0=合成)。"""
    idx = index_returns(close)
    rets, src = {}, {}
    for a, u in {"SPX1": "SPX", "NDX1": "NDX", "UST1": "UST"}.items():
        rets[a] = idx[u]
        src[a] = pd.Series(0.0, index=idx.index)
    for a, (u, lev, tk) in LEV_ASSETS.items():
        syn = synthetic_returns(idx[u], rf_pct, lev, er, spread)
        if real and tk in close:
            rr = _ret(close[tk])
            use = rr.notna()
            rets[a] = rr.where(use, syn)
            src[a] = use.astype(float)
        else:
            rets[a] = syn
            src[a] = pd.Series(0.0, index=idx.index)
    return pd.DataFrame(rets), pd.DataFrame(src)


def to_prices(rets: pd.DataFrame) -> pd.DataFrame:
    """收益 → 价格（第一笔有效收益的前一天 = 1）；数据开始前为 NaN。"""
    out = {}
    for c in rets.columns:
        r = rets[c]
        first = r.first_valid_index()
        if first is None:
            out[c] = pd.Series(np.nan, index=r.index)
            continue
        pos = r.index.get_loc(first)
        start = r.index[max(pos - 1, 0)]
        rr = r.loc[start:].fillna(0.0)
        rr.iloc[0] = 0.0
        out[c] = (1 + rr).cumprod().reindex(r.index)
    return pd.DataFrame(out)


def panel(end, er: float = ER, spread: float = SPREAD, real: bool = True) -> dict:
    """回测所需全部输入（截断到 ≤ end）。"""
    close, rf = load_raw(end)
    rets, src = asset_returns(close, rf, er, spread, real)
    px = to_prices(rets)
    spy = close["SPY"] if "SPY" in close else None
    qqq_bh = rets["NDX1"]          # QQQ 买入持有（1999 前用 ^NDX 价格指数）
    return {"close": px, "rets": rets, "src": src, "rf_pct": rf, "raw": close,
            "spy_ret": _ret(spy) if spy is not None else None, "qqq_ret": qqq_bh}


# ----------------------------------------------------------------------------- 核对
def tracking(real_r: pd.Series, syn_r: pd.Series, s=None, e=None) -> dict:
    x = pd.concat([real_r, syn_r], axis=1, keys=["real", "syn"]).loc[s:e].dropna()
    if len(x) < 50:
        return {}
    d = x["syn"] - x["real"]
    yrs = len(x) / 252
    c_real = (1 + x["real"]).prod() ** (1 / yrs) - 1
    c_syn = (1 + x["syn"]).prod() ** (1 / yrs) - 1
    yr = x.groupby(x.index.year).apply(lambda g: (1 + g["syn"]).prod() - (1 + g["real"]).prod())
    return {"区间": f"{x.index[0].date()}–{x.index[-1].date()}", "天数": len(x),
            "日收益相关": float(x.corr().iloc[0, 1]), "跟踪误差(年化)": float(d.std() * np.sqrt(252)),
            "真实CAGR": float(c_real), "合成CAGR": float(c_syn), "CAGR差(合成−真实)": float(c_syn - c_real),
            "日均差×252": float(d.mean() * 252), "分年差 最大绝对值": float(yr.abs().max()),
            "累计收益 真实": float((1 + x["real"]).prod() - 1), "累计收益 合成": float((1 + x["syn"]).prod() - 1)}


def validate(end, s=None, label: str = "开发期重叠", er: float = ER, spread: float = SPREAD) -> dict:
    close, rf = load_raw(end)
    idx = index_returns(close)
    out = {}
    for tk, (u, lev) in CHECK_PAIRS.items():
        if tk not in close:
            continue
        syn = synthetic_returns(idx[u], rf, lev, er, spread)
        out[tk] = tracking(_ret(close[tk]), syn, s, end)
    # 代理标的本身的核对
    out["代理: ^SP500TR vs SPY"] = tracking(_ret(close["SPY"]), idx["SPX"], "1993-02-01", end)
    out["代理: VUSTX vs TLT"] = tracking(_ret(close["TLT"]), _ret(close["VUSTX"]), "2002-07-31", end)
    out["代理: ^NDX(价格) vs QQQ"] = tracking(_ret(close["QQQ"]), _ret(close["^NDX"]), "1999-03-11", end)
    return {label: out, "参数": {"费率": er, "融资利差": spread}}


def check() -> dict:
    """开发期核对：只用 ≤ 2019-12-31 的重叠期（决定用不用合成序列、利差是否合理）。"""
    res = validate(DEV_END, label="开发期重叠(≤2019)")
    sens = {}
    for sp in (0.0, 0.0025, 0.005, 0.0075, 0.01):
        v = validate(DEV_END, label="x", spread=sp)["x"]
        sens[f"利差 {sp:.2%}"] = {k: round(v[k]["CAGR差(合成−真实)"], 4) for k in ["UPRO", "TQQQ", "TMF", "SSO", "QLD"]}
    res["利差敏感性(CAGR差 合成−真实)"] = sens
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tracking_dev.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                          encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: round(float(x), 4)))
    return res


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
