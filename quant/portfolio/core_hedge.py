"""模拟盘前向检验组合 core_hedge v1："股票底仓为主、趋势为保险"。

规则在看任何回测之前定死（2026-11-21，P7 测试集已打开之后的新方案 → 只能用模拟盘新数据验证）：
- 底仓：SPY 权重 = 0.85 × 波动率管理系数（目标波动 15%，上限 1.25 倍），系数取到 0.05 的整数倍以减少换手。
- 保险：0.35 × 趋势策略 C（原版 21 个 ETF、参数不变，自身目标波动 12%）。
- 两部分按代码相加。总杠杆最多约 1.1 + 0.35 × C 的总杠杆；风控另设上限（config 的 risk_profiles.core_hedge）。

    uv run python -m quant.portfolio.core_hedge      # 打印历史回测（看过测试集之后设计，仅供参考）
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

CORE_W, CORE_TV, CORE_MAX, CORE_GRID = 0.85, 0.15, 1.25, 0.05
HEDGE_W = 0.35
START_DATE = "2026-11-23"   # 模拟盘前向检验起点（第一个交易日）


def weights(close: pd.DataFrame) -> pd.DataFrame:
    """逐日目标权重（第 t 行只用 t 及以前的收盘价），与回测、实盘共用。"""
    from quant.strategies import regime, trend
    wc, _ = trend.target_weights(close)
    k = regime.vol_managed(close["SPY"].dropna(), target_vol=CORE_TV, max_lev=CORE_MAX)
    k = (np.round(k / CORE_GRID) * CORE_GRID).reindex(wc.index)
    w = wc * HEDGE_W
    w["SPY"] = w.get("SPY", 0.0) + (CORE_W * k).fillna(0.0)
    return w.fillna(0.0)


def backtest() -> dict:
    from quant.backtest import metrics as M
    from quant.backtest import report
    from quant.backtest.baselines import buy_hold, fixed_mix
    from quant.backtest.data import benchmark_returns, load_panel
    from quant.backtest.engine import CostModel, run_backtest
    from quant.config import ROOT
    p = load_panel(None, kind="etf")
    cm = CostModel.from_settings()
    runs = {"core_hedge": weights(p.close), "SPY": buy_hold(p.close, "SPY"),
            "60/40": fixed_mix(p.close, {"SPY": 0.6, "IEF": 0.4})}
    res = {k: run_backtest(w, p.open, p.close, rf_annual_pct=p.rf_annual_pct, costs=cm, start="2006-01-01")
           for k, w in runs.items()}
    periods = {"开发 2006–19": ("2006-01-01", "2019-12-31"), "验证 2020–22": ("2020-01-01", "2022-12-31"),
               "测试 2023–26H1（已看过）": ("2023-01-01", "2026-06-30"), "2026H2": ("2026-07-01", None),
               "2008": ("2008-01-01", "2008-12-31"), "2020 闪崩": ("2020-02-19", "2020-03-23"),
               "2022": ("2022-01-01", "2022-12-31")}
    out = {}
    for name, (s, e) in periods.items():
        out[name] = {}
        for k, bt in res.items():
            r = bt.returns.loc[s:e] if e else bt.returns.loc[s:]
            out[name][k] = {"年化": round(M.cagr(r), 4), "夏普": round(M.sharpe(r, p.rf_daily), 2),
                            "回撤": round(M.max_drawdown(r), 4), "区间收益": round(float((1 + r).prod() - 1), 4)}
    w = runs["core_hedge"].loc["2006":]
    out["平均总杠杆"] = round(float(w.abs().sum(axis=1).mean()), 2)
    out["平均净敞口"] = round(float(w.sum(axis=1).mean()), 2)
    out["最大总杠杆"] = round(float(w.abs().sum(axis=1).max()), 2)
    out["年化换手"] = round(float(res["core_hedge"].turnover.mean() * 252), 1)
    report.save("core_hedge", res, benchmark_returns("SPY"), p.rf_daily)
    (ROOT / "reports" / "core_hedge" / "backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                   encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    backtest()
