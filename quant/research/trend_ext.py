"""趋势策略 C 扩展品种：原版 30 个 ETF vs 扩展 61 个（规则、参数完全相同）。

    uv run python -m quant.research.trend_ext dev     # 开发期 2005–2019
    uv run python -m quant.research.trend_ext valid   # 验证期 2020–2022（只跑一次）
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from quant.backtest import report
from quant.backtest.data import Panel, benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.data import storage
from quant.strategies import trend
from quant.strategies.common import research_end

PERIODS = {"dev": ("2005-01-01", "2019-12-31"), "valid": ("2020-01-01", "2022-12-31")}
LOCK = ROOT / "reports" / "research_trend_ext" / "VALID_ALREADY_RUN.json"


def panel() -> Panel:
    cut = research_end()
    p = load_panel(None, kind="etf")
    x = storage.load("prices_extra_trend")
    piv = lambda f: x.pivot(index="date", columns="ticker", values=f).reindex(p.close.index)
    j = lambda a, f: a.join(piv(f), how="left").loc[:cut]
    return Panel(open=j(p.open, "open"), close=j(p.close, "close"), close_raw=j(p.close_raw, "close_raw"),
                 dollar_volume=j(p.dollar_volume, "dollar_volume"), rf_annual_pct=p.rf_annual_pct.loc[:cut])


def main(stage: str) -> None:
    if stage == "valid" and LOCK.exists():
        raise SystemExit("验证期已跑过，按规范不能再跑")
    p = panel()
    bench = benchmark_returns("SPY")
    s, e = PERIODS[stage]
    out = {}
    for name, groups in {"C 原版（30 个）": trend.GROUPS, "C 扩展（61 个）": trend.GROUPS_EXT}.items():
        w, info = trend.target_weights(p.close, groups=groups)
        res = run_backtest(w[w.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                           costs=CostModel.from_settings(), start="2005-01-01", end=research_end())
        out[name] = report.slice_result(res, s, e)
        print(name, "IDM", round(info["idm"], 2))
    report.print_report(f"趋势扩展品种（{stage}）", out, bench, p.rf_daily)
    report.save(f"research_trend_ext/{stage}", out, bench, p.rf_daily)
    if stage == "valid":
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps({"run": True}), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
