"""基准策略：用来验证回测引擎，也作为后续策略要打败的对照组。

    uv run python -m quant.backtest.baselines
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest import report
from quant.backtest.data import benchmark_returns, load_panel
from quant.backtest.engine import CostModel, run_backtest


def buy_hold(close: pd.DataFrame, ticker: str) -> pd.DataFrame:
    first = close[ticker].first_valid_index()
    return pd.DataFrame({ticker: [1.0]}, index=[first])


def fixed_mix(close: pd.DataFrame, mix: dict[str, float], freq: str = "ME") -> pd.DataFrame:
    """固定比例，每月最后一个交易日再平衡。"""
    c = close[list(mix)].dropna()
    dates = c.groupby(c.index.to_period("M")).tail(1).index
    return pd.DataFrame([mix] * len(dates), index=dates)


def trend_200dma(close: pd.DataFrame, risk: str = "SPY", safe: str = "IEF") -> pd.DataFrame:
    """SPY 收盘在 200 日均线上方持有 SPY，否则持有中期国债。"""
    c = close[[risk, safe]].dropna()
    above = c[risk] > c[risk].rolling(200).mean()
    w = pd.DataFrame({risk: above.astype(float), safe: (~above).astype(float)}, index=c.index)
    return w.iloc[200:]


def tsmom(close: pd.DataFrame, tickers: list[str], target_vol: float = 0.12) -> pd.DataFrame:
    """跨资产时间序列动量（策略 C 的最简预览）：
    每月末看过去 12 个月（跳过最近 1 个月）收益，正则做多、负则做空；
    按 60 日波动率倒数分配，组合层面缩放到目标波动。"""
    c = close[tickers]
    rets = c.pct_change(fill_method=None)
    mom = c.shift(21) / c.shift(252) - 1
    vol = rets.rolling(60).std() * np.sqrt(252)
    month_ends = c.groupby(c.index.to_period("M")).tail(1).index
    rows = {}
    for d in month_ends:
        s, v = np.sign(mom.loc[d]), vol.loc[d]
        ok = s.notna() & v.notna() & (v > 0)
        if ok.sum() < 3:
            continue
        raw = (s[ok] / v[ok])
        raw = raw / raw.abs().sum()
        # 用过去 60 日协方差估算组合波动，缩放到目标波动
        cov = rets.loc[:d, ok[ok].index].tail(60).cov() * 252
        pv = float(np.sqrt(raw.values @ cov.values @ raw.values))
        lev = min(target_vol / pv, 3.0) if pv > 0 else 0
        rows[d] = raw * lev
    return pd.DataFrame(rows).T.fillna(0.0)


def main() -> None:
    etfs = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "SHY", "LQD", "HYG", "TIP",
            "GLD", "SLV", "USO", "DBC", "UUP"]
    p = load_panel(etfs, kind="etf")
    bench = benchmark_returns("SPY")
    cm = CostModel.from_settings()
    kw = dict(rf_annual_pct=p.rf_annual_pct, costs=cm, execution="next_open", start="2005-01-01")

    strategies = {
        "买入持有SPY": buy_hold(p.close, "SPY"),
        "60/40股债": fixed_mix(p.close, {"SPY": 0.6, "IEF": 0.4}),
        "SPY 200日均线择时": trend_200dma(p.close),
        "跨资产动量(预览)": tsmom(p.close, etfs),
    }
    results = {k: run_backtest(w, p.open, p.close, **kw) for k, w in strategies.items()}

    # 引擎自检：零成本 + 收盘成交的买入持有，应与 SPY 复权收益完全一致
    chk = run_backtest(buy_hold(p.close, "SPY"), p.open, p.close, costs=CostModel.zero(),
                       execution="close", start="2005-01-01")
    spy_direct = float((1 + bench.loc[chk.returns.index[1]:chk.returns.index[-1]]).prod())
    print(f"引擎自检：引擎净值 {chk.equity.iloc[-1]:.6f}，SPY 直接复利 {spy_direct:.6f}，"
          f"差异 {abs(chk.equity.iloc[-1] - spy_direct):.2e}")

    report.print_report("基准策略（2005 年至今，扣除交易成本，次日开盘成交）", results, bench, p.rf_daily)
    d = report.save("baselines", results, bench, p.rf_daily)
    print(f"\n报告已保存：{d}")


if __name__ == "__main__":
    main()
