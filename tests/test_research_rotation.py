"""rotation 方向的测试：截断测试（无未来函数）+ 组合构建性质。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import rotation as R

N = 900
DATES = pd.bdate_range("2010-01-01", periods=N)
CHECK = [DATES[400], DATES[651], DATES[777], DATES[-1]]
COLS = sorted(set(R.SECTORS_EXT + R.DAA_RISKY + R.DAA_CASH + ["SPY", "SHY"]))


def fake_close(seed=0):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0003, 0.01, N) + np.sin(np.arange(N) / 50) * 0.002
    beta = rng.uniform(0.2, 1.5, len(COLS))
    r = mkt[:, None] * beta + rng.normal(0, 0.008, (N, len(COLS)))
    df = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=COLS)
    df.iloc[:450, df.columns.get_loc("XLRE")] = np.nan   # 晚上市
    df.iloc[:600, df.columns.get_loc("XLC")] = np.nan
    return df


def _rebal_check_dates(close):
    reb = R.rebalance_mask(close.index, "M")
    return [d for d in close.index[reb.to_numpy()] if d >= DATES[300]][::3] + CHECK


@pytest.mark.parametrize("name", list(R.config_grid()))
def test_no_lookahead(name):
    kind, prm = R.config_grid()[name]
    close = fake_close()
    full = R.build(close, kind, prm)
    assert full.abs().sum().sum() > 0
    for t in _rebal_check_dates(close):
        cut = R.build(close.loc[:t], kind, prm)
        if t in full.index:
            pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False, atol=1e-12)
        else:
            assert t not in cut.index  # 非调仓日：截断后也不应生成仓位


def test_rebalance_mask_is_first_trading_day():
    m = R.rebalance_mask(DATES, "M")
    picked = DATES[m.to_numpy()]
    assert all(picked[i].month != picked[i + 1].month for i in range(len(picked) - 1))
    assert all(DATES[DATES.get_loc(d) - 1].month != d.month for d in picked[1:])


def test_mn_is_beta_neutral_and_capped():
    close = fake_close(1)
    p = R.MNParams(score="m12_1", universe="core")
    w = R.mn_weights(close, p)
    r = close.pct_change(fill_method=None)
    beta = R.rolling_beta(r[w.columns], r["SPY"]).clip(*p.beta_clip)
    live = w.index[w.abs().sum(axis=1) > 0]
    assert len(live) > 10
    for d in live:
        assert abs(float((w.loc[d] * beta.loc[d]).sum())) < 1e-9
        assert w.loc[d].abs().sum() <= p.max_gross + 1e-9
        assert (w.loc[d] > 0).sum() == p.n and (w.loc[d] < 0).sum() == p.n


def test_daa_long_only_fully_invested():
    close = fake_close(2)
    w = R.daa_weights(close, R.DAAParams())
    live = w[w.abs().sum(axis=1) > 0]
    assert (live >= 0).all().all()
    np.testing.assert_allclose(live.sum(axis=1), 1.0)


def test_daa_canary_goes_to_cash_when_both_bad():
    close = fake_close(3)
    reb = R.rebalance_mask(DATES, "M")
    t = DATES[(DATES > DATES[690]) & reb.to_numpy()][0]
    crash = close.copy()
    crash.loc[DATES[680]:, ["EEM", "IEF"]] *= 0.7   # 两个金丝雀同时转负
    w = R.daa_weights(crash.loc[:t], R.DAAParams())
    assert w.index[-1] == t
    row = w.iloc[-1]
    assert row[[c for c in R.DAA_CASH]].sum() == pytest.approx(1.0)


def test_run_script_refuses_test_period():
    from quant.research import rotation_run
    with pytest.raises(PermissionError):
        rotation_run.load("2023-01-03")
