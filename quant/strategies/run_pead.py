"""策略 B 雏形（PEAD）评估。

    uv run python -m quant.strategies.run_pead --stage dev            # 6 个事先登记的配置，开发期 2010–2019
    uv run python -m quant.strategies.run_pead --stage valid --name X # 定稿配置跑一次验证期 2020–2022

选择规则（事先确定）：开发期扣费后夏普最高的配置，且最大回撤好于 −25%。
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from quant.backtest import metrics as M
from quant.backtest import report
from quant.backtest.data import benchmark_returns
from quant.backtest.engine import CostModel, run_backtest
from quant.config import ROOT
from quant.strategies import pead
from quant.strategies.run_p4 import dataset, trading_panel

PERIODS = {"dev": ("2010-01-01", "2019-12-31"), "valid": ("2020-01-01", "2022-12-31")}
LOCK = ROOT / "reports" / "pead_valid" / "VALID_ALREADY_RUN.json"


def run(ds, p, start, end):
    w = pead.weights(ds, p)
    tp = trading_panel()
    return run_backtest(w, tp.open, tp.close, rf_annual_pct=tp.rf_annual_pct, costs=CostModel.from_settings(),
                        start=start, end=end), w, tp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(PERIODS), default="dev")
    ap.add_argument("--name")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    ds = dataset(a.rebuild)
    if "sue_raw" not in ds:
        raise SystemExit("数据集里没有财报特征：先下载财报（python -m quant.data.earnings）再加 --rebuild")
    bench = benchmark_returns("SPY")
    s, e = PERIODS[a.stage]
    if a.stage == "dev":
        rows, results = {}, {}
        for name, p in pead.grid().items():
            res, w, tp = run(ds, p, s, e)
            m = M.summary(res.returns, bench, tp.rf_daily, res.turnover, res.gross_returns)
            ct = M.crisis_table(res.returns, bench).set_index("窗口")["策略"]
            rows[name] = {"年化": m["年化收益"], "夏普": m["夏普"], "回撤": m["最大回撤"], "Beta": m["Beta"],
                          "换手": m["年化换手(单边)"], "成本": m["成本拖累(年化)"],
                          "持仓数": float((w.drop(columns="SPY") != 0).sum(axis=1).mean()),
                          **{k[:7]: v for k, v in ct.items()}}
            results[name] = res
        t = pd.DataFrame(rows).T
        print(t.round(3).to_string())
        ok = t[t["回撤"] > -0.25]
        pick = ok["夏普"].idxmax() if len(ok) else None
        print(f"\n按事先规则选中：{pick}")
        report.save("pead_dev", results, bench, tp.rf_daily)
    else:
        if LOCK.exists():
            raise SystemExit(f"验证期已经跑过（{LOCK}），按规范不能再跑")
        p = pead.grid()[a.name]
        res, w, tp = run(ds, p, "2019-06-01", e)
        part = {f"PEAD {a.name}": report.slice_result(res, s, e)}
        report.print_report("PEAD 验证期 2020–2022", part, bench, tp.rf_daily)
        report.save("pead_valid", part, bench, tp.rf_daily)
        LOCK.write_text(json.dumps({"name": a.name}), encoding="utf-8")


if __name__ == "__main__":
    main()
