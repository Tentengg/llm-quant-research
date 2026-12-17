"""P3 正式评估：策略 C（趋势）、策略 D（波动率管理 + 压力缩放），分训练期 / 验证期报告。

    uv run python -m quant.strategies.run_p3

测试期（2023 起）被 guard_period 挡住，P7 之前不会运行。
"""
from __future__ import annotations

import pandas as pd

from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest
from quant.config import settings
from quant.data import storage, universe
from quant.strategies import regime, trend
from quant.strategies.common import guard_period, research_end


def stress_series(etf_close: pd.DataFrame) -> pd.Series:
    """etf_close 应已截断到研究期末；宽度数据同样截断，保证磁盘上不留测试期信号。"""
    if storage.exists("breadth_sp500_ma50"):
        br = storage.load("breadth_sp500_ma50").set_index("date")["breadth"]
    else:
        sp = load_panel(None, kind="stock")
        mask = universe.membership_mask(storage.load("sp500_intervals"), sp.close.index)
        br = regime.breadth_above_ma(sp.close, mask)
        storage.save(br.rename_axis("date").reset_index(), "breadth_sp500_ma50")
    br = br.loc[:etf_close.index.max()]
    st = regime.stress_score(regime.stress_features(etf_close, br))
    storage.save(st.rename_axis("date").reset_index(), "stress_score")
    return st


def combine(*parts: tuple[pd.DataFrame, float]) -> pd.DataFrame:
    idx = sorted(set().union(*[p.index for p, _ in parts]))
    cols = sorted(set().union(*[p.columns for p, _ in parts]))
    out = None
    for w, k in parts:
        x = w.reindex(index=idx, columns=cols).ffill().fillna(0.0) * k
        out = x if out is None else out + x
    return out


def build_sleeves(etf_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    st = stress_series(etf_close)
    scale = regime.risk_scale(st)
    wc, info = trend.target_weights(etf_close)
    vm = regime.vol_managed(etf_close["SPY"]).dropna().to_frame()
    c_vm = combine((wc, 1.0), (vm, 0.5))
    return {
        "C 趋势": wc,
        "D 波动管理SPY": vm,
        "D 波动管理SPY×压力缩放": vm.mul(scale.reindex(vm.index).fillna(1.0), axis=0),
        "C + 0.5×D": c_vm,
    }


def main() -> None:
    d = settings()["dates"]
    end = guard_period(d["valid"][1])
    p = load_panel(None, kind="etf")
    # 构建信号之前先把输入截断到研究期末：测试期数据完全不进入计算
    cut = research_end()
    p.open, p.close = p.open.loc[:cut], p.close.loc[:cut]
    bench = benchmark_returns("SPY")
    sleeves = build_sleeves(p.close)
    cm = CostModel.from_settings()
    full = {k: run_backtest(w[w.index >= "2004-06-01"], p.open, p.close, rf_annual_pct=p.rf_annual_pct,
                            costs=cm, start="2005-01-01", end=end) for k, w in sleeves.items()}
    for tag, (s, e) in {"train": d["etf_train"], "valid": d["valid"]}.items():
        part = {k: report.slice_result(v, s, e) for k, v in full.items()}
        title = {"train": "训练期 2005–2019", "valid": "验证期 2020–2022"}[tag]
        report.print_report(f"P3 {title}", part, bench, p.rf_daily)
        out = report.save(f"p3_{tag}", part, bench, p.rf_daily)
        print(f"报告：{out}")


if __name__ == "__main__":
    main()
