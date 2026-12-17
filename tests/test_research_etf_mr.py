"""etf_mr 方向的测试：截断测试（无未来函数）+ 组合构建性质。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import etf_mr as R

N = 700
DATES = pd.bdate_range("2010-01-01", periods=N)
COLS = sorted(set(R.SECTORS + R.COUNTRIES + R.BROAD + R.OTHER + ["^VIX"]))
CHECK = [DATES[300], DATES[401], DATES[455], DATES[523], DATES[610], DATES[-1]]


def fake_close(seed=0):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0003, 0.01, N)
    beta = rng.uniform(0.2, 1.5, len(COLS))
    r = mkt[:, None] * beta + rng.normal(0, 0.008, (N, len(COLS)))
    df = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=COLS)
    df["^VIX"] = 15 + 5 * np.abs(np.sin(np.arange(N) / 40)) + rng.normal(0, 1, N)
    df.iloc[:350, df.columns.get_loc("XLRE")] = np.nan   # 晚上市
    df.iloc[:500, df.columns.get_loc("XLC")] = np.nan
    df.iloc[420:423, df.columns.get_loc("EWO")] = np.nan  # 中间缺数据
    return df


@pytest.mark.parametrize("name", list(R.config_grid()))
def test_no_lookahead(name):
    kind, prm = R.config_grid()[name]
    close = fake_close()
    full = R.build(close, kind, prm)
    assert full.abs().sum().sum() > 0
    for t in CHECK:
        cut = R.build(close.loc[:t], kind, prm)
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t].reindex(cut.columns), check_names=False, atol=1e-12)


def test_cs_dollar_neutral_gross_one():
    close = fake_close(1)
    w = R.cs_weights(close, R.SECTORS, L=5, H=1)
    w = w.loc[DATES[100]:]
    assert np.allclose(w.sum(axis=1), 0, atol=1e-12)
    assert np.allclose(w.abs().sum(axis=1), 1, atol=1e-12)


def test_cs_buys_losers():
    close = fake_close(2)
    t = DATES[200]
    w = R.cs_weights(close, R.SECTORS, L=5, H=1).loc[t]
    rl = (close[R.SECTORS].loc[t] / close[R.SECTORS].shift(5).loc[t] - 1).dropna()
    assert w[rl.idxmin()] > 0 and w[rl.idxmax()] < 0


def test_lo_fully_invested_long_only():
    close = fake_close(3)
    w = R.lo_weights(close, R.SECTORS, L=5, H=5, K=3).loc[DATES[120]:]
    assert (w >= 0).all().all()
    assert np.allclose(w.sum(axis=1), 1, atol=1e-12)


def test_pair_state_machine():
    z = np.array([0, 2.5, 1.0, 0.1, -0.1, 0, -2.2, -1, np.nan, -3])
    pos = R._pair_state(z, 2.0, 0.0, 20)
    assert list(pos) == [0, -1, -1, -1, 0, 0, 1, 1, 0, 1]


def test_real_data_truncation():
    from quant.research.etf_mr_run import load
    try:
        p = load("2019-12-31")
    except Exception:
        pytest.skip("没有本地行情")
    for name in ["cs_ctry_L21_H21", "lo_sec_L5_H5_K3", "gatev_top10", "pairs_fixed_W60"]:
        kind, prm = R.config_grid()[name]
        full = R.build(p.close, kind, prm)
        for t in ["2008-10-15", "2015-08-24", "2019-12-31"]:
            t = p.close.index[p.close.index.searchsorted(pd.Timestamp(t))]
            cut = R.build(p.close.loc[:t], kind, prm)
            pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False, atol=1e-12)
