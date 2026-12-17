"""日历效应研究（quant/research/calendar_effects.py）的测试：截断测试 + 日历正确性。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import calendar_effects as ce
from quant.strategies import regime

N = 900
DATES = ce.trading_calendar("2015-01-01", "2019-12-31")[:N]
CHECK = [DATES[400], DATES[651], DATES[777], DATES[-1]]


def fake_etf(seed=0):
    rng = np.random.default_rng(seed)
    cols = ["SPY", "QQQ", "^VIX", "^VIX3M", "HYG", "IEF"]
    r = rng.normal(0.0003, 0.012, size=(N, len(cols)))
    r[:, 0] += np.sin(np.arange(N) / 40) * 0.004
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=cols)


def weights_from(close, cfg):
    st = regime.stress_score(regime.stress_features(close))
    return ce.target_weights(close, cfg, st)


@pytest.mark.parametrize("cfg", [
    ce.CalendarConfig(("fomc", "tom", "preholiday"), {"SPY": 1.0}, 0.6),
    ce.CalendarConfig(("fomc", "tom", "preholiday", "opex_week"), {"SPY": 1.0, "QQQ": 0.5}, None),
])
def test_truncation_no_lookahead(cfg):
    close = fake_etf()
    full = weights_from(close, cfg)
    assert full["SPY"].abs().sum() > 0
    if cfg.stress_max is not None:  # 压力过滤确实起作用（否则测试没有意义）
        unfiltered = ce.target_weights(close, ce.CalendarConfig(cfg.effects, cfg.weights, None))
        assert (unfiltered["SPY"] != full["SPY"]).any()
    for t in CHECK:
        cut = weights_from(close.loc[:t], cfg)
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False)
        # 截断前的所有日子也完全一致
        pd.testing.assert_frame_equal(cut, full.loc[:t])


def test_stress_filter_uses_previous_day():
    close = fake_etf(1)
    cfg = ce.CalendarConfig(("tom",), {"SPY": 1.0}, 0.5)
    st = pd.Series(0.0, index=DATES)
    base = ce.target_weights(close, cfg, st)
    d = base.index[base["SPY"] > 0][5]
    st_hi = st.copy()
    st_hi.loc[d] = 1.0                       # 当天压力高：不影响当天，只影响下一天
    w = ce.target_weights(close, cfg, st_hi)
    assert w.loc[d, "SPY"] == 1.0
    nxt = DATES[DATES.get_loc(d) + 1]
    assert w.loc[nxt, "SPY"] == 0.0


def test_rule_calendar_known_holidays():
    h = ce.nyse_holidays("2005-01-01", "2022-12-31")
    for d in ["2005-03-25", "2010-12-24", "2011-01-17", "2015-07-03", "2016-12-26", "2017-01-02",
              "2019-11-28", "2021-12-24", "2022-06-20", "2022-12-26"]:
        assert pd.Timestamp(d) in h, d
    # 2022-01-01 是周六：NYSE 不在 2021-12-31 补休
    assert pd.Timestamp("2021-12-31") not in h
    # 2021 年还没有 Juneteenth
    assert pd.Timestamp("2021-06-18") not in h


def test_fomc_list_is_scheduled_only():
    f = ce.FOMC_SCHEDULED
    assert f.is_unique and f.is_monotonic_increasing
    assert (f.day_of_week < 5).all()
    counts = pd.Series(f.year).value_counts()
    assert (counts.drop(2020) == 8).all() and counts[2020] == 7
    for unscheduled in ["2008-01-22", "2008-10-08", "2020-03-03", "2020-03-15", "2020-03-18"]:
        assert pd.Timestamp(unscheduled) not in f
    cal = ce.trading_calendar("2005-01-01", "2022-12-31")
    assert f.isin(cal).all()


def test_effect_flags_examples():
    cal = ce.trading_calendar("2019-11-01", "2020-01-31")
    fl = ce.effect_flags(cal)
    tom = fl.index[fl["tom"]]
    for d in ["2019-11-29", "2019-12-02", "2019-12-03", "2019-12-04", "2019-12-31",
              "2020-01-02", "2020-01-03", "2020-01-06"]:
        assert pd.Timestamp(d) in tom, d
    assert not fl.loc["2019-12-30", "tom"] and not fl.loc["2020-01-07", "tom"]
    assert fl.index[fl["preholiday"]].tolist() == pd.to_datetime(
        ["2019-11-27", "2019-12-24", "2019-12-31", "2020-01-17"]).tolist()
    assert fl.loc["2019-12-11", "fomc"] and fl.loc["2019-12-10", "fomc_pre"]
    assert fl.loc["2019-12-16":"2019-12-20", "opex_week"].all() and not fl.loc["2019-12-13", "opex_week"]


def test_position_is_held_into_effect_day():
    """execution=close：第 s 行的仓位承担第 s+1 天的收益，所以效应日前一天收盘必须持仓。"""
    close = fake_etf()
    w = ce.target_weights(close, ce.CalendarConfig(("fomc",), {"SPY": 2.0}))
    held = w.index[w["SPY"] > 0]
    nxt = [DATES[DATES.get_loc(d) + 1] for d in held if DATES.get_loc(d) + 1 < len(DATES)]
    fomc_in = ce.FOMC_SCHEDULED[(ce.FOMC_SCHEDULED > DATES[0]) & (ce.FOMC_SCHEDULED <= DATES[-1])]
    assert pd.DatetimeIndex(nxt).equals(fomc_in)
    assert set(w["SPY"].unique()) == {0.0, 2.0}
