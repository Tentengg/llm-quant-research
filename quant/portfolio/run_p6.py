"""P6 组合评估（开发期决定预算，验证期只跑一次）。

    uv run python -m quant.portfolio.run_p6 --stage dev
    uv run python -m quant.portfolio.run_p6 --stage valid
"""
from __future__ import annotations

import argparse

import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import settings
from quant.portfolio.combine import CombineParams, combine, run_sleeves
from quant.research import rotation
from quant.strategies import regime, trend
from quant.strategies.common import research_end
from quant.strategies.run_p3 import stress_series

PERIODS = {"dev": ("2006-01-01", "2019-12-31"), "valid": ("2020-01-01", "2022-12-31")}


def sleeves(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    wc, _ = trend.target_weights(close)
    vm = regime.vol_managed(close["SPY"]).dropna().to_frame()
    daa = rotation.build(close, "daa", rotation.DAAParams())
    return {"C 趋势": wc, "D 波动管理SPY": vm, "DAA 轮动": daa}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(PERIODS), default="dev")
    a = ap.parse_args()
    cut = research_end()
    p = load_panel(None, kind="etf")
    open_, close = p.open.loc[:cut], p.close.loc[:cut]
    rf = p.rf_annual_pct.loc[:cut]
    bench = benchmark_returns("SPY")
    sw = sleeves(close)
    # 子策略收益从 2005 年起算（给波动估计留出预热期），评估期从 2006 年开始
    sres = run_sleeves(sw, open_, close, rf, "2005-01-01", cut)
    sr = {k: v.returns for k, v in sres.items()}
    corr = pd.DataFrame(sr).loc[:PERIODS["dev"][1]].corr().round(2)
    print("子策略日收益相关系数（开发期）：\n", corr.to_string())
    stress = stress_series(close)
    scale = regime.risk_scale(stress)
    cal = close.loc["2005-01-01":].index
    variants = {
        "C+D 等风险": CombineParams(budgets={"C 趋势": 1, "D 波动管理SPY": 1}),
        "C+DAA 等风险": CombineParams(budgets={"C 趋势": 1, "DAA 轮动": 1}),
        "C+D+DAA 等风险": CombineParams(budgets={"C 趋势": 1, "D 波动管理SPY": 1, "DAA 轮动": 1}),
    }
    s, e = PERIODS[a.stage]
    results = {}
    for k, cp in variants.items():
        use = {n: sw[n] for n in cp.budgets}
        W, _ = combine(use, sr, cal, cp)
        results[k] = run_backtest(W, open_, close, rf_annual_pct=rf, costs=CostModel.from_settings(),
                                  start="2005-06-01", end=cut, rebalance_threshold=cp.rebalance_threshold)
        Wp, _ = combine(use, sr, cal, cp, risk_scale=scale)
        results[k + " ×压力缩放"] = run_backtest(Wp, open_, close, rf_annual_pct=rf, costs=CostModel.from_settings(),
                                              start="2005-06-01", end=cut, rebalance_threshold=cp.rebalance_threshold)
    part = {k: report.slice_result(v, s, e) for k, v in results.items()}
    for k, v in sres.items():
        part[k + "（单独）"] = report.slice_result(v, s, e)
    report.print_report(f"P6 组合（{a.stage} {s[:4]}–{e[:4]}）", part, bench, p.rf_daily)
    print("报告：", report.save(f"p6_{a.stage}", part, bench, p.rf_daily))


if __name__ == "__main__":
    main()
