"""内部人买入方向：开发期（≤2019）配置比较、定稿、留出期一次性检验。

    uv run python -m quant.research.insider_run prep        # 清洗事件 + 例行分类，存 insider_events
    uv run python -m quant.research.insider_run dev         # 开发期全部配置
    uv run python -m quant.research.insider_run final_dev   # 定稿配置开发期详细结果 + 门槛判定
    uv run python -m quant.research.insider_run holdout     # 留出期（只允许一次，门槛未过拒绝）
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.data.universe import membership_mask
from quant.research import insider as IN

DEV_START, DEV_END = "2008-03-01", "2019-12-31"
HO_START, HO_END = "2020-01-01", "2026-11-20"
OUT = ROOT / "reports" / "research_insider"
LOCK = OUT / "HOLDOUT_DONE.json"
COSTS = CostModel(slippage_bps=5.0, sec_fee_rate=0.0000278, borrow_annual=0.003, financing_spread_annual=0.01)

B = IN.Config()
# 开发期配置（事先列出，全部计数）
DEV_CONFIGS: dict[str, IN.Config] = {
    "A 全部高管董事 ≥25k H63": B,
    "B 金额≥100k H63": IN.with_cfg(B, min_value=100_000),
    "C 集中≥2人/30天 H63": IN.with_cfg(B, min_insiders=2),
    "D 集中≥3人/30天 H63": IN.with_cfg(B, min_insiders=3),
    "E 机会型(CMP) H63": IN.with_cfg(B, routine="opportunistic"),
    "F CEO/CFO H63": IN.with_cfg(B, who="ceo_cfo"),
    "G 全部 H126": IN.with_cfg(B, hold=126),
    "H 全部 H21": IN.with_cfg(B, hold=21),
}
FINAL: str | None = "B 金额≥100k H63"   # 开发期 8 个配置中扣费后 t 值最高


def gate(k: int) -> float:
    return 2 + 0.1 * k


def prep() -> pd.DataFrame:
    """全样本清洗 + 分类（每笔只依赖更早的申报，所以截断后结果一致；截断测试另外验证）。"""
    raw = storage.load("insider_trades")
    tr = IN.clean_trades(raw)
    p = load_panel(None, kind="stock")
    tr["routine"] = IN.classify_routine(tr)
    tr = IN.price_sanity(tr, p.close_raw)
    storage.save(tr, "insider_trades_clean")
    ev = IN.buy_events(tr)
    storage.save(ev, "insider_events")
    print(f"清洗后交易 {len(tr)}，买入事件 {len(ev)}；分类：{ev['routine'].value_counts().to_dict()}")
    return ev


def load_inputs(end: str):
    p = load_panel(None, kind="stock")
    etf = load_panel(["SPY"], kind="etf")
    iv = storage.load("sp500_intervals")
    ev = storage.load("insider_events")
    ev = ev[ev["filing_date"] <= pd.Timestamp(end)]
    close = p.close.loc[:end]
    member = membership_mask(iv, close.index).reindex(columns=close.columns).fillna(False)
    spy = etf.close["SPY"].loc[:end]
    o = p.open.join(etf.open[["SPY"]]).loc[:end]
    c = p.close.join(etf.close[["SPY"]]).loc[:end]
    return dict(ev=ev, close=close, member=member, spy=spy, open_bt=o, close_bt=c,
                rf=p.rf_annual_pct, rf_daily=p.rf_daily)


def weights_for(d, cfg: IN.Config) -> pd.DataFrame:
    return IN.target_weights(d["ev"], d["close"], d["member"], d["spy"], cfg)


def backtest(d, w, start, end, costs=COSTS):
    return run_backtest(w, d["open_bt"], d["close_bt"], rf_annual_pct=d["rf"], costs=costs, start=start, end=end)


def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))) if len(r) > 2 and r.std() > 0 else 0.0


def stats(bt, d, s, e, bench, w=None) -> dict:
    r, g = bt.returns.loc[s:e], bt.gross_returns.loc[s:e]
    sm = M.summary(r, bench.reindex(r.index), d["rf_daily"], bt.turnover.loc[s:e], g)
    out = {k: sm[k] for k in ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "相关系数", "年化换手(单边)", "成本拖累(年化)"]}
    out["扣费前夏普"] = M.sharpe(g, d["rf_daily"])
    out["t值(日均)"] = tstat(r)
    out["扣费前t值"] = tstat(g)
    if w is not None:
        ww = w.drop(columns="SPY").reindex(r.index).ffill()
        out["平均持股数"] = float((ww > 0).sum(axis=1).mean())
        out["平均多头敞口"] = float(ww.sum(axis=1).mean())
    out["危机窗口"] = {row["窗口"]: (round(row["策略"], 4), round(row["基准"], 4))
                   for _, row in M.crisis_table(r, bench.reindex(r.index)).iterrows()}
    out["分年"] = {int(y): round(v, 4) for y, v in M.yearly(r).items()}
    return out


def _fmt(o):
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    return str(o)


def dev() -> dict:
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    out = {}
    for name, cfg in DEV_CONFIGS.items():
        w = weights_for(d, cfg)
        bt = backtest(d, w, DEV_START, DEV_END)
        o = out[name] = stats(bt, d, DEV_START, DEV_END, bench, w)
        print(f"{name}: 夏普 {o['夏普']:.2f} (费前 {o['扣费前夏普']:.2f})  t {o['t值(日均)']:.2f} (费前 {o['扣费前t值']:.2f})"
              f"  年化 {o['年化收益']:.2%}  回撤 {o['最大回撤']:.2%}  Beta {o['Beta']:.2f}  换手 {o['年化换手(单边)']:.1f}"
              f"  成本 {o['成本拖累(年化)']:.2%}  持股 {o['平均持股数']:.0f}  敞口 {o['平均多头敞口']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_all.json").write_text(json.dumps({"配置数(累计)": len(DEV_CONFIGS), "结果": out},
                                                 ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")
    return out


def reference_returns(end: str, start: str) -> dict[str, pd.Series]:
    """SPY、策略 C、core_hedge v1 的扣费后日收益（ETF 输入先截断到 end）。"""
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    etf = load_panel(None, kind="etf")
    cl = etf.close.loc[:end]
    wc, _ = trend.target_weights(cl)
    wh = core_hedge.weights(cl)
    cm = CostModel.from_settings()
    run = lambda w: run_backtest(w, etf.open.loc[:end], cl, rf_annual_pct=etf.rf_annual_pct, costs=cm,
                                 start=start, end=end).returns
    return {"SPY": benchmark_returns("SPY"), "策略C": run(wc), "core_hedge": run(wh)}


def portfolio_block(r: pd.Series, refs: dict, rf_daily: pd.Series, s, e) -> dict:
    r = r.loc[s:e]
    ch = refs["core_hedge"].reindex(r.index).fillna(0.0)
    mix = 0.8 * ch + 0.2 * r
    return {"相关系数": {k: float(r.corr(v.reindex(r.index))) for k, v in refs.items()},
            "core_hedge 单独": {"夏普": M.sharpe(ch, rf_daily), "回撤": M.max_drawdown(ch), "年化": M.cagr(ch)},
            "80/20 组合": {"夏普": M.sharpe(mix, rf_daily), "回撤": M.max_drawdown(mix), "年化": M.cagr(mix)}}


def variants(base: IN.Config) -> dict[str, tuple[IN.Config, CostModel]]:
    return {"Beta对冲(5bp)": (base, COSTS),
            "Beta对冲(零成本,参考)": (base, CostModel.zero()),
            "只做多(5bp)": (IN.with_cfg(base, mode="long"), COSTS)}


def final_dev() -> dict:
    if FINAL is None:
        raise RuntimeError("先在 FINAL 填入定稿配置")
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    refs = reference_returns(DEV_END, DEV_START)
    res, out = {}, {}
    for name, (cfg, cm) in variants(DEV_CONFIGS[FINAL]).items():
        w = weights_for(d, cfg)
        bt = backtest(d, w, DEV_START, DEV_END, costs=cm)
        res[name] = bt
        out[name] = stats(bt, d, DEV_START, DEV_END, bench, w)
        out[name]["组合"] = portfolio_block(bt.returns, refs, d["rf_daily"], DEV_START, DEV_END)
    # 诊断（不计入配置数）：只做多组合 相对 当天成分股等权组合 的日超额（剔除"等权 vs 市值加权"的规模效应）
    ret = d["close"].pct_change(fill_method=None)
    ew = ret.where(d["member"].shift(1, fill_value=False)).mean(axis=1)
    ex = (res["只做多(5bp)"].returns - ew.reindex(res["只做多(5bp)"].returns.index)).loc[DEV_START:DEV_END]
    out["诊断:只做多-等权成分股"] = {"年化超额": float(ex.mean() * 252), "t值": tstat(ex)}
    k = len(DEV_CONFIGS)
    t = out["Beta对冲(5bp)"]["t值(日均)"]
    out["开发期门槛"] = {"定稿": FINAL, "配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": t, "通过": bool(t > gate(k))}
    report.save("research_insider/dev_final", res, bench, d["rf_daily"])
    (OUT / "dev_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")
    print(json.dumps(out["开发期门槛"], ensure_ascii=False, default=_fmt))
    return out


SEGMENTS = {"留出期全段": (HO_START, HO_END), "2020–22": (HO_START, "2022-12-31"),
            "2023–26": ("2023-01-01", HO_END), "2020 闪崩": ("2020-02-19", "2020-03-23"),
            "2022 熊市": ("2022-01-03", "2022-10-12")}


def holdout() -> dict:
    """留出期 2020-01-01 – 2026-11-20，只允许运行一次；开发期门槛未通过则拒绝。"""
    if LOCK.exists():
        raise PermissionError(f"留出期已经跑过（{LOCK}），禁止再次运行")
    dev_file = OUT / "dev_final.json"
    if not dev_file.exists():
        raise PermissionError("没有开发期定稿结果（先运行 final_dev）")
    g = json.loads(dev_file.read_text(encoding="utf-8"))["开发期门槛"]
    if not g["通过"]:
        raise PermissionError(f"开发期门槛未通过（t={g['定稿t值']} ≤ {g['门槛 2+0.1k']}），不得进入留出期")
    LOCK.write_text(json.dumps({"运行时间": datetime.now().isoformat(timespec="seconds"), "配置": FINAL},
                               ensure_ascii=False), encoding="utf-8")
    d = load_inputs(HO_END)
    bench = benchmark_returns("SPY")
    refs = reference_returns(HO_END, HO_START)
    res, out = {}, {}
    for name, (cfg, cm) in variants(DEV_CONFIGS[FINAL]).items():
        w = weights_for(d, cfg)
        bt = backtest(d, w, HO_START, HO_END, costs=cm)
        res[name] = bt
        out[name] = {seg: stats(bt, d, s, e, bench, w) for seg, (s, e) in SEGMENTS.items()}
        out[name]["组合"] = portfolio_block(bt.returns, refs, d["rf_daily"], HO_START, HO_END)
    m = out["Beta对冲(5bp)"]["留出期全段"]
    out["采用标准"] = {"夏普>0.5": bool(m["夏普"] > 0.5), "t>2": bool(m["t值(日均)"] > 2)}
    out["采用标准"]["结论"] = "通过" if all(out["采用标准"].values()) else "未通过"
    report.save("research_insider/holdout", res, bench, d["rf_daily"])
    (OUT / "holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")
    print(json.dumps(out["采用标准"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"
    {"prep": prep, "dev": dev, "final_dev": final_dev, "holdout": holdout}[cmd]()
