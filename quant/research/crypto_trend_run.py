"""crypto_trend 运行脚本。

    uv run python -m quant.research.crypto_trend_run dev         # 开发期 14 个配置网格（输入截断到 2019-12-31）
    uv run python -m quant.research.crypto_trend_run final_dev   # 定稿配置开发期详表 + 开发期门槛
    uv run python -m quant.research.crypto_trend_run holdout     # 留出期 2020-01-01 – 2026-11-20，只允许一次（锁文件）
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest.data import load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.research import crypto_trend as CT
from quant.research import crypto_trend_data as D

OUT = ROOT / "reports" / "research_crypto_trend"
LOCK = OUT / "HOLDOUT_DONE.json"
DEV_START, DEV_END = "2015-01-01", "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"
COSTS = (15.0, 30.0, 50.0)
MAIN_COST = 30.0
DEV_WIN = {"2018 熊市(BTC 顶→底)": ("2017-12-17", "2018-12-15"), "2019H2 回落": ("2019-06-26", "2019-12-17"),
           "2015-16 人民币/油价(美股)": ("2015-08-10", "2016-02-11"), "2018Q4(美股)": ("2018-10-01", "2018-12-24"),
           "2017 牛市": ("2017-01-01", "2017-12-31")}
HO_SEG = {"留出期全段": (HO_START, HO_END), "2020–21 牛市": ("2020-01-01", "2021-12-31"),
          "2022 熊市(日历年)": ("2022-01-01", "2022-12-31"), "2023–26": ("2023-01-01", HO_END),
          "2020 闪崩": ("2020-02-19", "2020-03-23"), "2021-05 崩盘": ("2021-05-12", "2021-07-20"),
          "2021-11→2022-11 熊市": ("2021-11-10", "2022-11-21"), "LUNA": ("2022-05-05", "2022-05-18"),
          "FTX": ("2022-11-06", "2022-11-21"), "2025 关税暴跌": ("2025-02-19", "2025-04-08")}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def _fmt(x):
    if isinstance(x, (np.floating, float)):
        return round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")


def load_inputs(end: str) -> dict:
    close = D.load(end=end)
    spy = load_panel(["SPY"], kind="etf")
    rf_pct = spy.rf_annual_pct.loc[:end]
    cal = close.index
    rf = rf_pct.reindex(cal.union(rf_pct.index)).ffill().reindex(cal).fillna(0.0)
    rf_daily_c = (1 + rf / 100.0) ** (1 / CT.ANN_C) - 1
    btc_r = close["BTC"].pct_change(fill_method=None)
    return {"close": close, "rf_pct": rf_pct, "rf_c": rf_daily_c, "btc_r": btc_r}


def reference_returns(end: str, start: str) -> dict:
    """SPY、策略 C、core_hedge v1 的扣费后日收益（交易日日历；ETF 输入截断到 end）。"""
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    etf = load_panel(None, kind="etf")
    o, c = etf.open.loc[:end], etf.close.loc[:end]
    cm = CostModel.from_settings()
    run = lambda w: run_backtest(w, o, c, rf_annual_pct=etf.rf_annual_pct, costs=cm, start=start, end=end).returns
    wc, _ = trend.target_weights(c)
    spy = c["SPY"].pct_change(fill_method=None).loc[start:end]
    return {"SPY": spy, "策略C": run(wc), "core_hedge": run(core_hedge.weights(c)),
            "rf_daily": etf.rf_daily.loc[start:end], "trading_days": c.loc[start:end].index}


def portfolio_block(r_cal: pd.Series, refs: dict, s, e, extra: dict | None = None) -> dict:
    """core_hedge 90% + 本策略 10%（每个交易日再平衡到 90/10，再平衡成本忽略）vs core_hedge 单独。"""
    td = refs["trading_days"]
    td = td[(td >= pd.Timestamp(s)) & (td <= pd.Timestamp(e))]
    rt = CT.to_trading_days(r_cal.loc[s:e], td)
    ch = refs["core_hedge"].reindex(rt.index).fillna(0.0)
    rf = refs["rf_daily"]
    out = {"相关系数(交易日)": {k: float(rt.corr(refs[k].reindex(rt.index))) for k in ["SPY", "策略C", "core_hedge"]}}

    def blk(x):
        d = {"年化": M.cagr(x), "夏普": M.sharpe(x, rf), "回撤": M.max_drawdown(x)}
        y22 = x.loc["2022-01-01":"2022-12-31"]
        if len(y22) > 100:
            d["2022 年收益"] = float((1 + y22).prod() - 1)
            d["2022 回撤"] = M.max_drawdown(y22)
        return d
    out["core_hedge 单独"] = blk(ch)
    out["90/10 组合(本策略)"] = blk(0.9 * ch + 0.1 * rt)
    out["80/20 组合(本策略)"] = blk(0.8 * ch + 0.2 * rt)
    for k, v in (extra or {}).items():
        vt = CT.to_trading_days(v.loc[s:e], td)
        out[f"90/10 组合({k})"] = blk(0.9 * ch + 0.1 * vt.reindex(rt.index).fillna(0.0))
    return out


def dev() -> dict:
    d = load_inputs(DEV_END)
    rows = []
    for cfg in CT.grid():
        res = CT.simulate(d["close"], cfg, MAIN_COST, d["rf_pct"], start=DEV_START, end=DEV_END)
        st = CT.stats(res, d["rf_c"], d["btc_r"])
        rows.append({"配置": cfg.name, **st})
        print(cfg.name, {k: round(st[k], 3) for k in ["年化收益", "夏普", "t值(日均)", "最大回撤", "年化换手(单边)"]},
              flush=True)
    for name, coins in [("BTC 买入持有", ["BTC"]), ("BTC+ETH 等权买入持有(2016 起)", ["BTC", "ETH"])]:
        s0 = DEV_START if coins == ["BTC"] else "2016-01-01"
        st = CT.stats(CT.buy_hold(d["close"], coins, start=s0, end=DEV_END), d["rf_c"], d["btc_r"])
        rows.append({"配置": name, **st})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_grid.csv", index=False)
    print(df[["配置", "年化收益", "夏普", "t值(日均)", "最大回撤", "年化换手(单边)", "平均仓位"]].round(3).to_string())
    return df


FINAL: CT.Config | None = None   # final_dev 按事先定好的选择规则（30bp 下 t 值最高）从 dev_grid.csv 读取


def select_final() -> CT.Config:
    df = pd.read_csv(OUT / "dev_grid.csv")
    df = df[df["配置"].str.contains(r"\|")]
    best = df.loc[df["t值(日均)"].idxmax(), "配置"]
    return next(c for c in CT.grid() if c.name == best)


def variants(cfg: CT.Config) -> dict:
    from dataclasses import replace
    other = ("BTC", "ETH") if cfg.coins == ("BTC",) else ("BTC",)
    v = {f"定稿 {cfg.name} @{int(c)}bp": (cfg, c, 0) for c in COSTS}
    v[f"定稿 @30bp 晚一天成交"] = (cfg, MAIN_COST, 1)
    v[f"同信号 另一品种 {'+'.join(other)} @30bp"] = (replace(cfg, coins=other), MAIN_COST, 0)
    return v


def run_block(d: dict, cfg: CT.Config, s, e, windows: dict, refs: dict) -> tuple[dict, dict]:
    out, rets = {}, {}
    for name, (c, cost, lag) in variants(cfg).items():
        res = CT.simulate(d["close"], c, cost, d["rf_pct"], lag=lag, start=s, end=e)
        rets[name] = res["returns"]
        blk = {"全段": CT.stats(res, d["rf_c"], d["btc_r"], s, e)}
        for w, (ws, we) in windows.items():
            if pd.Timestamp(ws) >= pd.Timestamp(s) and pd.Timestamp(we) <= pd.Timestamp(e):
                blk[w] = CT.stats(res, d["rf_c"], d["btc_r"], ws, we)
        out[name] = blk
    bh = {"BTC 买入持有": CT.buy_hold(d["close"], ["BTC"], start=s, end=e),
          "BTC+ETH 等权买入持有": CT.buy_hold(d["close"], ["BTC", "ETH"], start=max(pd.Timestamp(s), pd.Timestamp("2016-01-01")), end=e)}
    for name, res in bh.items():
        rets[name] = res["returns"]
        blk = {"全段": CT.stats(res, d["rf_c"], d["btc_r"], s, e)}
        for w, (ws, we) in windows.items():
            if pd.Timestamp(ws) >= pd.Timestamp(s) and pd.Timestamp(we) <= pd.Timestamp(e):
                rr = res["returns"].loc[ws:we]
                blk[w] = {"区间收益": float((1 + rr).prod() - 1), "最大回撤": CT.max_dd(rr)}
        out[name] = blk
    main = f"定稿 {cfg.name} @30bp"
    out["组合层面"] = portfolio_block(rets[main], refs, s, e, extra={"BTC 买入持有": rets["BTC 买入持有"]})
    return out, rets


def final_dev() -> dict:
    cfg = select_final()
    d = load_inputs(DEV_END)
    refs = reference_returns(DEV_END, DEV_START)
    out, _ = run_block(d, cfg, DEV_START, DEV_END, DEV_WIN, refs)
    k = len(CT.grid())
    t = out[f"定稿 {cfg.name} @30bp"]["全段"]["t值(日均)"]
    out["定稿配置"] = asdict(cfg)
    out["开发期门槛"] = {"配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": t, "通过": bool(t > gate(k))}
    _dump(out, "dev_final.json")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


def robust_dev() -> dict:
    """开发期稳健性（不参与选择）：定稿信号用在 LTC（2014 起）、BTC+ETH+LTC；XRP/BCH 开发期太短（2017-11 起）不做。"""
    from dataclasses import replace
    cfg = select_final()
    d = load_inputs(DEV_END)
    out = {}
    for coins in [("LTC",), ("BTC", "ETH", "LTC")]:
        c = replace(cfg, coins=coins)
        out[c.name] = CT.stats(CT.simulate(d["close"], c, MAIN_COST, d["rf_pct"], start=DEV_START, end=DEV_END),
                               d["rf_c"], d["btc_r"])
    out["LTC 买入持有"] = CT.stats(CT.buy_hold(d["close"], ["LTC"], start=DEV_START, end=DEV_END), d["rf_c"], d["btc_r"])
    _dump(out, "dev_robust.json")
    print(json.dumps({k: {m: round(v[m], 3) for m in ["年化收益", "夏普", "t值(日均)", "最大回撤", "年化换手(单边)"]}
                      for k, v in out.items()}, ensure_ascii=False, indent=1))
    return out


def holdout() -> dict:
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    dev_file = OUT / "dev_final.json"
    if not dev_file.exists() or not (ROOT / "quant" / "research" / "crypto_trend_prereg.md").exists():
        raise PermissionError("没有开发期定稿结果或 prereg（先运行 final_dev 并写 prereg）")
    dv = json.loads(dev_file.read_text(encoding="utf-8"))
    g = dv["开发期门槛"]
    if not g["通过"]:
        raise PermissionError(f"开发期门槛未通过（t={g['定稿t值']:.2f} ≤ {g['门槛 2+0.1k']:.2f}），不得进入留出期")
    c = dv["定稿配置"]
    cfg = CT.Config(**{**c, "coins": tuple(c["coins"]), "tsmom_lb": tuple(c["tsmom_lb"]),
                       "ewmac_fast": tuple(c["ewmac_fast"]), "cta_mom": tuple(c["cta_mom"])})
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": cfg.name},
                               ensure_ascii=False), encoding="utf-8")
    d = load_inputs(HO_END)
    refs = reference_returns(HO_END, HO_START)
    out, rets = run_block(d, cfg, HO_START, HO_END, HO_SEG, refs)
    m = out[f"定稿 {cfg.name} @30bp"]["全段"]
    b = out["BTC 买入持有"]["全段"]
    out["采用标准"] = {"夏普>0.5": bool(m["夏普"] > 0.5), "t>2": bool(m["t值(日均)"] > 2),
                     "夏普>BTC买入持有 或 回撤<BTC一半": bool(m["夏普"] > b["夏普"] or abs(m["最大回撤"]) < 0.5 * abs(b["最大回撤"]))}
    out["采用标准"]["结论"] = "通过" if all(out["采用标准"].values()) else "未通过"
    _dump(out, "holdout.json")
    pd.DataFrame(rets).to_csv(OUT / "holdout_returns.csv")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


if __name__ == "__main__":
    {"dev": dev, "final_dev": final_dev, "robust_dev": robust_dev, "holdout": holdout}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()
