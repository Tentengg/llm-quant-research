"""回测引擎测试：每个用例的正确答案都可以手算。"""
import numpy as np
import pandas as pd
import pytest

from quant.backtest import metrics as M
from quant.backtest.engine import CostModel, run_backtest

D = pd.bdate_range("2024-01-01", periods=6)


def px(*cols):
    return pd.DataFrame({f"A{i}": c for i, c in enumerate(cols)}, index=D[: len(cols[0])], dtype=float)


def tw(rows: dict, cols):
    return pd.DataFrame(rows, index=cols).T


def test_buy_hold_close_execution_matches_price_ratio():
    c = px([100, 101, 99, 105, 110, 108])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    assert r.equity.iloc[-1] == pytest.approx(108 / 100)


def test_next_open_execution_misses_first_overnight_gap():
    c = px([100, 101, 99, 105, 110, 108])
    o = px([100, 103, 100, 104, 111, 109])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, o, c, costs=CostModel.zero(), execution="next_open")
    # 第 0 天收盘出信号，第 1 天开盘 103 买入
    assert r.equity.iloc[-1] == pytest.approx(108 / 103)
    assert r.returns.iloc[1] == pytest.approx(101 / 103 - 1)


def test_signal_cannot_capture_same_day_jump():
    """第 3 天价格翻倍；第 3 天才出的买入信号不能吃到这次上涨。"""
    c = px([100, 100, 100, 200, 200, 200])
    t = pd.DataFrame({"A0": [0.0, 1.0]}, index=[D[0], D[3]])
    for ex in ("close", "next_open"):
        r = run_backtest(t, c, c, costs=CostModel.zero(), execution=ex)
        assert r.equity.iloc[-1] == pytest.approx(1.0), ex


def test_slippage_charged_on_trade_value():
    c = px([100, 100, 100, 100, 100, 100])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    cm = CostModel(slippage_bps=10, sec_fee_rate=0, borrow_annual=0, financing_spread_annual=0)
    r = run_backtest(t, c, c, costs=cm, execution="close")
    assert r.returns.iloc[0] == pytest.approx(-0.001)
    assert r.equity.iloc[-1] == pytest.approx(0.999)


def test_daily_rebalanced_50_50():
    a, b = [100, 110, 99, 99, 120, 100], [50, 50, 55, 44, 44, 46]
    c = px(a, b)
    t = pd.DataFrame({"A0": 0.5, "A1": 0.5}, index=D)
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    exp = 0.5 * c["A0"].pct_change() + 0.5 * c["A1"].pct_change()
    assert np.allclose(r.returns.iloc[1:], exp.iloc[1:])


def test_short_borrow_fee_accrues():
    c = px([100] * 6)
    t = pd.DataFrame({"A0": [-1.0]}, index=[D[0]])
    cm = CostModel(slippage_bps=0, sec_fee_rate=0, borrow_annual=0.252, financing_spread_annual=0)
    r = run_backtest(t, c, c, costs=cm, execution="close")
    assert np.allclose(r.returns.iloc[1:], -0.001, rtol=1e-2)  # 每天约 0.1%
    assert r.exposure["short"].iloc[1] == pytest.approx(1.0, rel=1e-2)


def test_short_profits_when_price_falls():
    c = px([100, 90, 90, 90, 90, 90])
    t = pd.DataFrame({"A0": [-1.0]}, index=[D[0]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    assert r.returns.iloc[1] == pytest.approx(0.10)


def test_leverage_pays_financing():
    c = px([100] * 6)
    t = pd.DataFrame({"A0": [2.0]}, index=[D[0]])
    cm = CostModel(slippage_bps=0, sec_fee_rate=0, borrow_annual=0, financing_spread_annual=0.0252)
    r = run_backtest(t, c, c, costs=cm, execution="close")
    assert np.allclose(r.returns.iloc[1:], -0.0001, rtol=1e-2)


def test_cash_earns_risk_free():
    c = px([100] * 6)
    t = pd.DataFrame({"A0": [0.0]}, index=[D[0]])
    rf = pd.Series(5.0, index=D)
    r = run_backtest(t, c, c, rf_annual_pct=rf, costs=CostModel.zero(), execution="close")
    assert r.returns.iloc[1] == pytest.approx(1.05 ** (1 / 252) - 1)


def test_participation_limit_clips_trade():
    c = px([100] * 6)
    dv = px([1_000_000.0] * 6)
    t = pd.DataFrame({"A0": [1.0]}, index=[D[1]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close", capital=1_000_000,
                     dollar_volume=dv, max_participation=0.01)
    # 前一天成交额 100 万 × 1% = 1 万 = 净值 1%
    assert r.weights["A0"].iloc[-1] == pytest.approx(0.01)
    assert r.clipped.sum() == pytest.approx(0.99)


def test_position_liquidated_when_prices_stop():
    c = px([100, 100, 110, np.nan, np.nan, np.nan])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    assert r.weights["A0"].iloc[3] == 0.0
    assert r.equity.iloc[-1] == pytest.approx(1.10)


def test_signal_before_start_carries_into_window():
    c = px([100, 101, 102, 103, 104, 105])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close", start=D[2])
    assert r.equity.iloc[-1] == pytest.approx(105 / 102)


# ---- 以下为独立审查发现的问题的回归测试 ----

def test_weekend_signal_executes_next_trading_day():
    """周六的换仓信号应在周一执行（以前会被静默丢弃）。"""
    days = pd.bdate_range("2024-01-01", "2024-01-12")
    c = pd.DataFrame({"A": 100.0, "B": [100.0] * 5 + [150.0] * 5}, index=days)
    c.loc["2024-01-08":"2024-01-09", "B"] = 100.0  # 周一、周二仍为 100，周三起涨到 150
    # close 模式周一收盘买入；next_open 模式周二开盘买入，两者都应吃到周三的上涨
    t = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-06"]))
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    assert r.equity.iloc[-1] == pytest.approx(1.5)
    r2 = run_backtest(t, c, c, costs=CostModel.zero(), execution="next_open")
    assert r2.equity.iloc[-1] == pytest.approx(1.5)


def test_single_missing_day_keeps_position_and_gap_return():
    c = px([100, 100, np.nan, 100, 120, 130])
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, c, c, costs=CostModel.zero(), execution="close")
    assert r.equity.iloc[-1] == pytest.approx(1.30)
    c2 = px([100, 100, np.nan, 110, 110, 110])  # 缺口期间的涨幅也要算进去
    r2 = run_backtest(t, c2, c2, costs=CostModel.zero(), execution="close")
    assert r2.equity.iloc[-1] == pytest.approx(1.10)


def test_missing_open_keeps_daily_return_in_next_open_mode():
    c = px([100, 100, 110, 110, 110, 110])
    o = c.copy()
    o.iloc[2, 0] = np.nan
    t = pd.DataFrame({"A0": [1.0]}, index=[D[0]])
    r = run_backtest(t, o, c, costs=CostModel.zero(), execution="next_open")
    assert r.equity.iloc[-1] == pytest.approx(1.10)


def test_liquidation_rescales_remaining_weights():
    c = px([100, 100, np.nan, np.nan, np.nan, np.nan], [100] * 6)
    t = pd.DataFrame({"A0": [0.5], "A1": [0.5]}, index=[D[0]])
    cm = CostModel(slippage_bps=100, sec_fee_rate=0, borrow_annual=0, financing_spread_annual=0)
    r = run_backtest(t, c, c, costs=cm, execution="close")
    eq_after = r.equity.iloc[2]
    # 建仓花 1% 滑点后 A1 市值 0.5、净值 0.99；平掉 A0（市值 0.5）再花 0.005 → 净值 0.985
    assert eq_after == pytest.approx(0.985)
    assert r.weights["A1"].iloc[2] == pytest.approx(0.5 / 0.985)
    assert r.weights["A1"].iloc[-1] == pytest.approx(r.weights["A1"].iloc[2])


def test_short_proceeds_earn_no_interest_by_default():
    c = px([100] * 6)
    t = pd.DataFrame({"A0": [-1.0]}, index=[D[0]])
    rf = pd.Series(5.0, index=D)
    r = run_backtest(t, c, c, rf_annual_pct=rf, costs=CostModel.zero(), execution="close")
    # 只有自有资金（1 倍净值）计息，空头卖出所得不计息
    assert r.returns.iloc[1] == pytest.approx(1.05 ** (1 / 252) - 1)


def test_drawdown_counts_first_day_loss():
    r = pd.Series([-0.2, 0.0, 0.05], index=D[:3])
    assert M.max_drawdown(r) == pytest.approx(-0.2)


def test_metrics_hand_computed():
    r = pd.Series([0.1, -0.5, 0.2], index=D[:3])
    assert M.max_drawdown(r) == pytest.approx(-0.5)
    assert M.period_return(r, D[0], D[2]) == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    flat = pd.Series([0.001] * 252, index=pd.bdate_range("2020-01-01", periods=252))
    assert M.cagr(flat) == pytest.approx(1.001 ** 252 - 1)
    bench = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    b, corr = M.beta_corr(2 * bench, bench)
    assert b == pytest.approx(2.0) and corr == pytest.approx(1.0)
