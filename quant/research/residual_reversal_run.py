"""行业残差短期反转：开发期探索 / 留出期一次性检验。

    uv run python -m quant.research.residual_reversal_run dev        # 开发期 ≤2019，输入先截断到 2019-12-31
    uv run python -m quant.research.residual_reversal_run holdout    # 留出期 2020-01-01 – 2026-11-20，只允许运行一次
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.data.universe import membership_mask
from quant.research import residual_reversal as RR

DEV_END = "2019-12-31"
DEV_START = "2008-05-01"
HO_START, HO_END = "2020-01-01", "2026-11-20"
OUT = ROOT / "reports" / "research_residual_reversal"
LOCK = OUT / "HOLDOUT_DONE.json"
COSTS = CostModel(slippage_bps=5.0, sec_fee_rate=0.0000278, borrow_annual=0.003, financing_spread_annual=0.01)

B = RR.Config()
# 开发期试过的全部配置（含被否决的），按轮次追加，不删除。
DEV_CONFIGS: dict[str, RR.Config] = {
    # 第 1 轮：文献常见设定
    "A L5H5 q10 日调": B,
    "B L1H1 q10 日调": RR.with_cfg(B, lookback=1, hold=1),
    "C L1H5 q10 日调": RR.with_cfg(B, lookback=1, hold=5),
    "D L5H5 q20 日调": RR.with_cfg(B, q=0.20),
    "E L5H5 q10 周调": RR.with_cfg(B, rebalance="weekly"),
    "F L3H3 q10 日调": RR.with_cfg(B, lookback=3, hold=3),
    # 第 2 轮：第 1 轮扣费前夏普 0.4–0.8，但每单位换手的毛利（约 4bp）低于 5bp 成本 -> 专攻降换手 / 提高每笔毛利
    "G L5 缓冲 q10/出30": RR.with_cfg(B, buffer_exit=0.30),
    "H L5H5 q10 VIX缩放": RR.with_cfg(B, vix_mode="scale"),
    "I L5H5 q10 VIX门控": RR.with_cfg(B, vix_mode="gate"),
    "J L5H10 q10 日调": RR.with_cfg(B, hold=10),
    "K L5H5 q5 日调": RR.with_cfg(B, q=0.05),
    # 第 3 轮（诊断，不用于选型）：J 改为当天收盘成交，衡量 next_open 执行损失了多少
    "L J+收盘成交(诊断)": RR.with_cfg(B, hold=10),
}
FINAL = "J L5H10 q10 日调"          # 开发期 t 值最高的配置
CLOSE_EXEC = {"L J+收盘成交(诊断)"}


def gate(k: int) -> float:
    return 2 + 0.1 * k


def load_inputs(end: str | None):
    p = load_panel(None, kind="stock")
    etf = load_panel(["SPY", "^VIX"], kind="etf")
    iv = storage.load("sp500_intervals")
    sec = storage.load("sp500_sectors").set_index("ticker")["sector"]
    earn = pd.read_parquet(ROOT / "data" / "earnings.parquet")
    cut = (lambda df: df.loc[:end]) if end else (lambda df: df)
    close, close_raw = cut(p.close), cut(p.close_raw)
    member = membership_mask(iv, close.index).reindex(columns=close.columns).fillna(False)
    if end:
        earn = earn[pd.to_datetime(earn["announce_date"]) <= pd.Timestamp(end)]
    vix = cut(etf.close["^VIX"])
    o = cut(p.open.join(etf.open[["SPY"]]))
    c = cut(p.close.join(etf.close[["SPY"]]))
    return dict(close=close, close_raw=close_raw, member=member, sector=sec, earn=earn, vix=vix,
                open_bt=o, close_bt=c, rf=p.rf_annual_pct, rf_daily=p.rf_daily)


def weights_for(d, cfg: RR.Config) -> pd.DataFrame:
    return RR.target_weights(d["close"], d["close_raw"], d["member"], d["sector"], d["earn"], cfg, d["vix"])


def backtest(d, w, start, end, costs=COSTS):
    return run_backtest(w, d["open_bt"], d["close_bt"], rf_annual_pct=d["rf"], costs=costs, start=start, end=end)


def tstat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(len(r))) if len(r) > 2 else float("nan")


def stats(bt, d, s, e, bench) -> dict:
    r, g = bt.returns.loc[s:e], bt.gross_returns.loc[s:e]
    sm = M.summary(r, bench.reindex(r.index), d["rf_daily"], bt.turnover, g)
    out = {k: sm[k] for k in ["年化收益", "年化波动", "夏普", "最大回撤", "Beta", "相关系数", "年化换手(单边)", "成本拖累(年化)"]}
    out["扣费前夏普"] = M.sharpe(g, d["rf_daily"])
    out["t值(日均)"] = tstat(r)
    out["扣费前t值"] = tstat(g)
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


def dev(names: list[str] | None = None) -> dict:
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    res, out = {}, {}
    for name, cfg in DEV_CONFIGS.items():
        if names and name.split()[0] not in names:
            continue
        w = weights_for(d, cfg)
        bt = (run_backtest(w, d["open_bt"], d["close_bt"], rf_annual_pct=d["rf"], costs=COSTS, execution="close",
                           start=DEV_START, end=DEV_END) if name in CLOSE_EXEC else backtest(d, w, DEV_START, DEV_END))
        res[name] = bt
        out[name] = stats(bt, d, DEV_START, DEV_END, bench)
        o = out[name]
        print(f"{name}: 夏普 {o['夏普']:.2f} (费前 {o['扣费前夏普']:.2f})  t {o['t值(日均)']:.2f}  年化 {o['年化收益']:.3%}"
              f"  回撤 {o['最大回撤']:.2%}  换手 {o['年化换手(单边)']:.0f}  成本 {o['成本拖累(年化)']:.2%}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(names) if names else "all"
    (OUT / f"dev_{tag}.json").write_text(json.dumps({"配置数(累计)": len(DEV_CONFIGS), "结果": out},
                                                    ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")
    return out


def reference_returns(end: str | None, start: str) -> dict[str, pd.Series]:
    """SPY、策略 C、core_hedge v1 的扣费后日收益（ETF 输入先截断到 end）。"""
    from quant.portfolio import core_hedge
    from quant.strategies import trend
    etf = load_panel(None, kind="etf")
    cl = etf.close.loc[:end] if end else etf.close
    wc, _ = trend.target_weights(cl)
    wh = core_hedge.weights(cl)
    cm = CostModel.from_settings()
    o, c = (etf.open.loc[:end], etf.close.loc[:end]) if end else (etf.open, etf.close)
    run = lambda w: run_backtest(w, o, c, rf_annual_pct=etf.rf_annual_pct, costs=cm, start=start, end=end).returns
    return {"SPY": benchmark_returns("SPY"), "策略C": run(wc), "core_hedge": run(wh)}


def portfolio_block(r: pd.Series, refs: dict, rf_daily: pd.Series, s, e) -> dict:
    r = r.loc[s:e]
    ch = refs["core_hedge"].reindex(r.index).fillna(0.0)
    mix = 0.8 * ch + 0.2 * r
    return {"相关系数": {k: float(r.corr(v.reindex(r.index))) for k, v in refs.items()},
            "core_hedge 单独": {"夏普": M.sharpe(ch, rf_daily), "回撤": M.max_drawdown(ch), "年化": M.cagr(ch)},
            "80/20 组合": {"夏普": M.sharpe(mix, rf_daily), "回撤": M.max_drawdown(mix), "年化": M.cagr(mix)}}


def variants(base: RR.Config) -> dict[str, tuple[RR.Config, CostModel]]:
    return {"多空(5bp)": (base, COSTS),
            "多空(零成本,参考)": (base, CostModel.zero()),
            "只做多(不对冲)": (RR.with_cfg(base, mode="long"), COSTS),
            "只做多(SPY对冲)": (RR.with_cfg(base, mode="long_hedged"), COSTS)}


def final_dev() -> dict:
    d = load_inputs(DEV_END)
    bench = benchmark_returns("SPY")
    refs = reference_returns(DEV_END, DEV_START)
    res, out = {}, {}
    for name, (cfg, cm) in variants(DEV_CONFIGS[FINAL]).items():
        bt = backtest(d, weights_for(d, cfg), DEV_START, DEV_END, costs=cm)
        res[name] = bt
        out[name] = stats(bt, d, DEV_START, DEV_END, bench)
        out[name]["组合"] = portfolio_block(bt.returns, refs, d["rf_daily"], DEV_START, DEV_END)
    k = len(DEV_CONFIGS)
    t = out["多空(5bp)"]["t值(日均)"]
    out["开发期门槛"] = {"配置数k": k, "门槛 2+0.1k": gate(k), "定稿t值": t, "通过": bool(t > gate(k))}
    report.save("research_residual_reversal/dev_final", res, bench, d["rf_daily"])
    (OUT / "dev_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_fmt))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if cmd == "dev":
        dev(sys.argv[2:] or None)
    elif cmd == "final_dev":
        final_dev()
    elif cmd == "holdout":
        from quant.research.residual_reversal_holdout import holdout
        holdout()
