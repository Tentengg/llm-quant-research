"""crypto_trend 截断测试与口径测试（用合成数据，不依赖本地行情文件）。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import crypto_trend as CT


def _prices(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    btc = 300 * np.exp(np.cumsum(rng.normal(0.002, 0.04, n)))
    eth = 1 * np.exp(np.cumsum(rng.normal(0.003, 0.06, n)))
    df = pd.DataFrame({"BTC": btc, "ETH": eth}, index=idx)
    df.iloc[:200, 1] = np.nan  # ETH 晚上市
    return df


@pytest.mark.parametrize("cfg", CT.grid(), ids=lambda c: c.name)
def test_truncation_weights_identical(cfg):
    close = _prices()
    rf = pd.Series(2.0, index=pd.bdate_range("2014-12-01", "2018-12-31"))
    full = CT.simulate(close, cfg, 30.0, rf)["weights"]
    for t in ["2015-11-03", "2016-06-15", "2017-02-28"]:
        cut = CT.simulate(close.loc[:t], cfg, 30.0, rf.loc[:t])["weights"]
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False)
        pd.testing.assert_frame_equal(cut, full.loc[:t])


def test_long_only_no_leverage():
    close = _prices()
    for cfg in CT.grid():
        w = CT.simulate(close, cfg, 30.0)["weights"]
        assert (w >= -1e-12).all().all()
        assert (w.sum(axis=1) <= 1 + 1e-9).all()


def test_signal_uses_past_only():
    """在 t 之后改价格，不改变 t 及以前的信号。"""
    close = _prices()
    t = close.index[500]
    bumped = close.copy()
    bumped.loc[close.index > t] *= 3.0
    for s in ["sma", "tsmom", "cta"]:
        cfg = CT.Config(signal=s, sizing="vt", coins=("BTC", "ETH"))
        a = CT.raw_targets(close, cfg).loc[:t]
        b = CT.raw_targets(bumped, cfg).loc[:t]
        pd.testing.assert_frame_equal(a, b)


def test_returns_timing_and_costs():
    """t 日成交后的仓位赚 t+1 日收益；成本 = bps × |Δw|。"""
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    close = pd.DataFrame({"BTC": [100, 110, 121, 121, 60.5]}, index=idx)
    cfg = CT.Config(signal="none", sizing="full", coins=("BTC",), buffer=0.0)
    res = CT.simulate(close, cfg, 30.0)
    r = res["returns"]
    assert r.iloc[0] == pytest.approx(-0.003)          # 第一天买入，只付成本
    assert r.iloc[1] == pytest.approx(0.10)            # 第二天赚 10%
    assert r.iloc[4] == pytest.approx(-0.5)


def test_to_trading_days_weekend_compounding():
    cal = pd.date_range("2024-01-05", "2024-01-09", freq="D")   # 周五 – 周二
    r = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=cal)
    td = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    out = CT.to_trading_days(r, td)
    assert out.loc["2024-01-05"] == pytest.approx(0.01)
    assert out.loc["2024-01-08"] == pytest.approx(1.02 * 1.03 * 1.04 - 1)  # 周六、周日并入周一
    assert out.loc["2024-01-09"] == pytest.approx(0.05)
