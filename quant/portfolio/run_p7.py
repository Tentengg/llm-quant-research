"""P7 最终检验：按 quant/portfolio/p7_prereg.md 定稿的组合，依次跑验证期、测试期、额外样本外，各一次。

    uv run python -m quant.portfolio.run_p7

运行后写锁文件 reports/p7/P7_ALREADY_RUN.json，再次运行会拒绝（测试集只能打开一次）。
"""
from __future__ import annotations

import json

import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.baselines import buy_hold, fixed_mix
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.portfolio.combine import CombineParams, combine, run_sleeves
from quant.strategies import regime, trend
from quant.strategies.run_p3 import stress_series

LOCK = ROOT / "reports" / "p7" / "P7_ALREADY_RUN.json"
PERIODS = {"valid": ("2020-01-01", "2022-12-31"), "test": ("2023-01-01", "2026-06-30"),
           "post": ("2026-07-01", None)}
FINAL = CombineParams(budgets={"C 趋势": 1, "D 波动管理SPY": 1}, target_vol=0.108)


def main() -> None:
    if LOCK.exists():
        raise SystemExit(f"P7 已经运行过（{LOCK}），测试集只能打开一次")
    p = load_panel(None, kind="etf")
    close, open_, rf = p.close, p.open, p.rf_annual_pct
    bench = benchmark_returns("SPY")
    wc, _ = trend.target_weights(close)
    vm = regime.vol_managed(close["SPY"]).dropna().to_frame()
    sw = {"C 趋势": wc, "D 波动管理SPY": vm}
    sres = run_sleeves(sw, open_, close, rf, "2005-01-01", close.index.max())
    sr = {k: v.returns for k, v in sres.items()}
    scale = regime.risk_scale(stress_series(close))
    cal = close.loc["2005-01-01":].index
    W, _ = combine(sw, sr, cal, FINAL, risk_scale=scale)
    cm = CostModel.from_settings()
    final = run_backtest(W, open_, close, rf_annual_pct=rf, costs=cm, start="2005-06-01")
    spy = run_backtest(buy_hold(close, "SPY"), open_, close, rf_annual_pct=rf, costs=cm, start="2005-06-01")
    mix = run_backtest(fixed_mix(close, {"SPY": 0.6, "IEF": 0.4}), open_, close, rf_annual_pct=rf, costs=cm,
                       start="2005-06-01")
    out = {}
    for tag, (s, e) in PERIODS.items():
        e = e or str(close.index.max().date())
        part = {"最终组合": report.slice_result(final, s, e), "SPY 买入持有": report.slice_result(spy, s, e),
                "60/40": report.slice_result(mix, s, e)}
        report.print_report(f"P7 {tag} {s} – {e}", part, bench, p.rf_daily)
        report.save(f"p7/{tag}", part, bench, p.rf_daily)
        m = M.summary(part["最终组合"].returns, bench, p.rf_daily, part["最终组合"].turnover,
                      part["最终组合"].gross_returns)
        out[tag] = {k: (round(v, 4) if isinstance(v, float) else str(v)) for k, v in m.items()}
    t = out["test"]
    verdict = "通过" if (t["夏普"] > 0.5 and t["最大回撤"] > -0.20) else "未通过"
    out["判定"] = verdict
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n判定：", verdict)


if __name__ == "__main__":
    main()
