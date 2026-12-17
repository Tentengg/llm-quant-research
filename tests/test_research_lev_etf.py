"""lev_etf 截断测试与口径测试（合成数据，不依赖本地行情文件）。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quant.research import lev_etf as LE
from quant.research import lev_etf_data as LD

N = 900
DATES = pd.bdate_range("2005-01-03", periods=N)
CHECK = [DATES[420], DATES[611], DATES[777], DATES[-1]]


def fake_rets(seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vol = 0.01 * (1 + 0.8 * np.sin(np.arange(N) / 90) ** 2)          # 波动聚集
    drift = 0.0006 * np.sign(np.sin(np.arange(N) / 120))              # 趋势段
    spx = rng.normal(drift, vol)
    ndx = 1.3 * spx + rng.normal(0, 0.006, N)
    ust = -0.3 * spx + rng.normal(0.0002, 0.006, N)
    r = pd.DataFrame({"SPX1": spx, "NDX1": ndx, "UST1": ust}, index=DATES)
    r.iloc[0] = np.nan
    r.iloc[:150, 2] = np.nan                                           # 国债晚开始
    rf = pd.Series(2.0, index=DATES)
    for a, u in [("SPX3", "SPX1"), ("NDX3", "NDX1")]:
        r[a] = LD.synthetic_returns(r[u], rf, 3)
    return r


EXTRA = [LE.Config(index="MIX", target_vol=0.3, defensive="ust_trend", freq="M"),
         LE.Config(index="NDX", target_vol=0.4, defensive="cash", freq="D"),
         LE.Config(index="SPX", target_vol=0.2, defensive="ust_trend", weekday=2),
         LE.Config(index="SPX", target_vol=0.3, defensive="cash", trend=False),
         LE.Config(index="MIX", target_vol=0.3, defensive="cash", vol_target=False)]


@pytest.mark.parametrize("cfg", LE.grid() + EXTRA, ids=lambda c: c.name)
def test_truncation_target_weights_identical(cfg):
    r = fake_rets()
    full = LE.target_weights(r, cfg)
    full_s = LE.exec_schedule(full, cfg, lag=1)
    assert full.abs().sum().sum() > 0
    for t in CHECK:
        cut = LE.target_weights(r.loc[:t], cfg)
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False)
        pd.testing.assert_frame_equal(cut, full.loc[:t])
        cs = LE.exec_schedule(cut, cfg, lag=1)
        pd.testing.assert_frame_equal(cs, full_s.loc[:t])


@pytest.mark.parametrize("cfg", [LE.grid()[0], LE.grid()[9], LE.grid()[-1]], ids=lambda c: c.name)
def test_truncation_backtest_positions_identical(cfg):
    """整条流水线（信号 → 成交日 → 引擎）：用截至 t 的数据回测，t 当天持仓与全样本回测完全相同。"""
    r = fake_rets(1)
    px = LD.to_prices(r)
    rf = pd.Series(2.0, index=DATES)
    full = LE.run(px, r, rf, cfg, start=DATES[300], end=DATES[-1])
    for t in CHECK:
        cut = LE.run(px.loc[:t], r.loc[:t], rf.loc[:t], cfg, start=DATES[300], end=t)
        np.testing.assert_allclose(cut.weights.loc[t].to_numpy(), full.weights.loc[t].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(cut.returns.to_numpy(), full.returns.loc[:t].to_numpy(), atol=1e-12)


def test_signal_uses_past_only():
    r = fake_rets(2)
    t = DATES[500]
    bumped = r.copy()
    bumped.loc[DATES > t] = bumped.loc[DATES > t] * -3.0
    for cfg in LE.grid():
        a = LE.target_weights(r, cfg).loc[:t]
        b = LE.target_weights(bumped, cfg).loc[:t]
        pd.testing.assert_frame_equal(a, b)


def test_long_only_no_margin():
    r = fake_rets(3)
    for cfg in LE.grid() + EXTRA:
        w = LE.target_weights(r, cfg)
        assert (w >= -1e-12).all().all()
        assert (w.sum(axis=1) <= 1 + 1e-9).all()
        assert (w[["SPX3", "NDX3"]].sum(axis=1) * 3 <= cfg.lmax + 1e-9).all()


def test_exposure_rule():
    """E = 趋势 × min(3, 目标波动/预测波动)，3 倍 ETF 权重 = E/3，剩余进 TLT（若 TLT 趋势向上）。"""
    r = fake_rets(4)
    cfg = LE.Config(index="SPX", target_vol=0.3, defensive="ust_trend")
    w = LE.target_weights(r, cfg)
    lv = LE.level(r["SPX1"])
    tr = LE.trend_on(lv, 200)
    vol = LE.vol_forecast(r["SPX1"], (10, 60))
    E = (tr * (0.3 / vol).clip(upper=3)).fillna(0)
    pd.testing.assert_series_equal(w["SPX3"], E / 3, check_names=False)
    ut = LE.trend_on(LE.level(r["UST1"]), 200).fillna(0)
    pd.testing.assert_series_equal(w["UST1"], (1 - E / 3) * ut, check_names=False)
    # 预测波动 = 两个 EWMA 的较大者
    v10 = r["SPX1"].ewm(span=10, min_periods=10).std() * np.sqrt(252)
    v60 = r["SPX1"].ewm(span=60, min_periods=60).std() * np.sqrt(252)
    pd.testing.assert_series_equal(vol.dropna(), np.maximum(v10, v60).dropna(), check_names=False)


def test_synthetic_formula():
    idx = pd.bdate_range("2020-01-01", periods=3)
    r = pd.Series([np.nan, 0.01, -0.02], index=idx)
    rf = pd.Series([4.0, 4.0, 4.0], index=idx)
    s = LD.synthetic_returns(r, rf, 3, er=0.0095, spread=0.005)
    assert s.iloc[1] == pytest.approx(0.03 - 2 * (0.04 + 0.005) / 252 - 0.0095 / 252)
    assert s.iloc[2] == pytest.approx(-0.06 - 2 * 0.045 / 252 - 0.0095 / 252)


def test_index_splicing_priority():
    idx = pd.bdate_range("1987-12-28", "1988-01-08")
    close = pd.DataFrame(index=idx)
    close["^GSPC"] = np.linspace(100, 110, len(idx))
    close["^SP500TR"] = np.nan
    close.loc[idx >= "1988-01-04", "^SP500TR"] = np.linspace(200, 212, (idx >= "1988-01-04").sum())
    close["^NDX"] = np.linspace(50, 55, len(idx))
    close["QQQ"] = np.nan
    close["VUSTX"] = np.linspace(10, 11, len(idx))
    close["TLT"] = np.nan
    r = LD.index_returns(close)
    g = close["^GSPC"].pct_change() + LD.GSPC_DIV_YIELD / 252
    tr = close["^SP500TR"].pct_change()
    assert r.loc["1987-12-30", "SPX"] == pytest.approx(g.loc["1987-12-30"])
    assert r.loc["1988-01-04", "SPX"] == pytest.approx(g.loc["1988-01-04"])     # TR 第一天无收益 → 仍用 GSPC
    assert r.loc["1988-01-06", "SPX"] == pytest.approx(tr.loc["1988-01-06"])
    assert r.loc["1988-01-06", "NDX"] == pytest.approx(close["^NDX"].pct_change().loc["1988-01-06"])


def test_weekly_signal_day_and_lag():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05",     # 周二（周一元旦休市）、周三、周五
                            "2024-01-08", "2024-01-09", "2024-01-16", "2024-01-17"])  # 1-15 MLK 休市
    sd = LE.signal_days(idx, "W")
    assert list(idx[sd.to_numpy()]) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-16")]
    tw = pd.DataFrame({"SPX3": np.arange(7.0) / 10, "NDX3": 0.0, "UST1": 0.0}, index=idx)
    s = LE.exec_schedule(tw, LE.Config(), lag=1)
    assert list(s.index) == [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-09"), pd.Timestamp("2024-01-17")]
    assert list(s["SPX3"]) == [0.0, 0.3, 0.5]
    s0 = LE.exec_schedule(tw, LE.Config(), lag=0)
    assert list(s0.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-16")]


def test_backtest_t_plus_1_close_timing():
    """信号日 t 的目标在 t+1 收盘成交：t+1 当天的收益仍由旧仓位承担。"""
    idx = pd.bdate_range("2024-01-01", periods=6)        # 周一起
    px = pd.DataFrame({"SPX3": [100, 100, 110, 121, 121, 60.5], "NDX3": 100.0, "UST1": 100.0}, index=idx)
    sched = pd.DataFrame({"SPX3": [1.0], "NDX3": [0.0], "UST1": [0.0]}, index=[idx[1]])  # 周一信号 → 周二成交
    from quant.backtest.engine import CostModel, run_backtest
    res = run_backtest(sched, px, px, costs=CostModel.zero(), execution="close", start=idx[0])
    r = res.returns
    assert r.loc[idx[1]] == pytest.approx(0.0)       # 周二收盘才买入
    assert r.loc[idx[2]] == pytest.approx(0.10)
    assert r.loc[idx[5]] == pytest.approx(-0.5)


def test_rolling_36m_and_years():
    idx = pd.bdate_range("2000-01-03", "2004-12-31")
    r = pd.Series(0.0, index=idx)
    r.loc["2001-06-01"] = -0.5
    r.loc["2003-03-03"] = 1.5
    roll = LE.rolling_36m(r)
    assert roll.index[0] == pd.Period("2002-12", freq="M")
    assert roll.loc[pd.Period("2002-12", freq="M")] == pytest.approx(-0.5)
    assert roll.loc[pd.Period("2004-05", freq="M")] == pytest.approx(0.5 * 2.5 - 1)
    assert roll.loc[pd.Period("2004-06", freq="M")] == pytest.approx(1.5)
    yrs = LE.calendar_years(r)
    assert yrs.loc[2001] == pytest.approx(-0.5) and yrs.loc[2003] == pytest.approx(1.5)


def test_orders_counter():
    idx = pd.bdate_range("2024-01-01", periods=4)
    px = pd.DataFrame({"SPX3": [100.0, 110, 110, 110], "UST1": 100.0}, index=idx)
    W = pd.DataFrame({"SPX3": [0.5, 0.5 * 1.1 / 1.05, 0.2, 0.2], "UST1": [0.0, 0.0, 0.0, 0.3]}, index=idx)
    # 第 0 天建仓 1 笔；第 1 天只是漂移；第 2 天卖 SPX3；第 3 天买 UST1
    assert LE.orders_per_year(W, px) == pytest.approx(3 / (4 / 252))


def test_holdout_lock_refuses_rerun(tmp_path, monkeypatch):
    from quant.research import lev_etf_run as RUN
    monkeypatch.setattr(RUN, "LOCK", tmp_path / "HOLDOUT_DONE.json")
    (tmp_path / "HOLDOUT_DONE.json").write_text("{}")
    with pytest.raises(PermissionError):
        RUN.holdout()


def test_dev_loader_refuses_post_2019():
    from quant.research import lev_etf_run as RUN
    with pytest.raises(PermissionError):
        RUN.guard_dev("2020-01-02")
    assert RUN.guard_dev("2019-12-31") == pd.Timestamp("2019-12-31")
    assert replace(LE.Config(), freq="M").name.endswith("|M")
