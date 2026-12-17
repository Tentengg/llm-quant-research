"""vrp 方向：截断测试（无未来函数）+ 仓位规则的基本性质。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quant.research import vrp

N = 900
DATES = pd.bdate_range("2016-06-01", periods=N)   # 跨过 2018-02-28 杠杆调整日
CHECK = [DATES[300], DATES[431], DATES[650], DATES[-1]]


def fake_close(seed=0):
    rng = np.random.default_rng(seed)
    spy = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, N)))
    vix = 15 * np.exp(np.cumsum(rng.normal(0, 0.06, N)) * 0.3 + np.sin(np.arange(N) / 40) * 0.4)
    vix3m = 17 * np.exp(np.cumsum(rng.normal(0, 0.02, N)) * 0.2)
    df = pd.DataFrame({"SPY": spy, "^VIX": vix, "^VIX3M": vix3m, "^VIX9D": vix * np.exp(rng.normal(0, 0.05, N)),
                       "HYG": 80 * np.exp(np.cumsum(rng.normal(0, 0.004, N))),
                       "IEF": 100 * np.exp(np.cumsum(rng.normal(0, 0.003, N))),
                       "SVXY": 50 * np.exp(np.cumsum(rng.normal(0.001, 0.03, N))),
                       "VIXY": 30 * np.exp(np.cumsum(rng.normal(-0.002, 0.04, N)))}, index=DATES)
    df.iloc[:40, df.columns.get_loc("SVXY")] = np.nan   # 晚上市
    return df


CONFIGS = list(vrp.GRID.values()) + [replace(vrp.FROZEN, stress_max=0.6, v9_max=1.0, vix_ma_max=1.1)]


@pytest.mark.parametrize("p", CONFIGS)
def test_weights_have_no_lookahead(p):
    close = fake_close()
    br = pd.Series(np.random.default_rng(5).uniform(0.2, 0.8, N), index=DATES)
    full = vrp.target_weights(close, p, br)
    assert full.abs().sum().sum() > 0
    for t in CHECK:
        cut = vrp.target_weights(close.loc[:t], p, br.loc[:t])
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False, atol=1e-12)


def test_frozen_rule_properties():
    close = fake_close(1)
    p = vrp.FROZEN
    w = vrp.target_weights(close, p)
    term = close["^VIX"] / close["^VIX3M"]
    # 期限倒挂（或相等）时不持有 SVXY；从不做空；尾部预算：−1× 时 ≤15%，−0.5× 时 ≤30%
    assert (w.loc[term >= p.term_max, "SVXY"] == 0).all()
    assert (w >= 0).all().all()
    assert (w.loc[w.index < vrp.LEVERAGE_CUT, "SVXY"] <= 0.15 + 1e-12).all()
    assert (w.loc[w.index >= vrp.LEVERAGE_CUT, "SVXY"] <= 0.30 + 1e-12).all()
    assert (w.loc[close["SVXY"].isna(), "SVXY"] == 0).all()
    assert (w["VIXY"] == 0).all()


def test_long_vol_leg_only_when_inverted():
    close = fake_close(2)
    p = vrp.GRID["g10 只做多VIXY(term>1) 0.2"]
    w = vrp.target_weights(close, p)
    term = close["^VIX"] / close["^VIX3M"]
    assert (w["SVXY"] == 0).all()
    assert (w.loc[term > 1.0, "VIXY"] == 0.2).all() and (w.loc[term <= 1.0, "VIXY"] == 0).all()


def test_inputs_never_exceed_research_end():
    with pytest.raises(PermissionError):
        vrp.load_inputs("2023-01-03")
