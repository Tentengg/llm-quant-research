"""GDELT 危机关注度研究（quant/research/gdelt*.py）的测试：截断测试 + 时间对齐 + 解析。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import gdelt as G
from quant.research import gdelt_data as GD
from quant.strategies import regime

TDAYS = pd.bdate_range("2016-06-01", "2019-12-31")
CAL = pd.date_range("2017-01-01", "2019-12-31", freq="D")
CHECK = [pd.Timestamp("2018-02-05"), pd.Timestamp("2018-10-10"), pd.Timestamp("2019-05-13"), TDAYS[-1]]


def fake_etf(seed=0):
    rng = np.random.default_rng(seed)
    cols = ["SPY", "^VIX", "^VIX3M", "HYG", "IEF"]
    r = rng.normal(0.0003, 0.012, size=(len(TDAYS), len(cols)))
    r[:, 0] += np.sin(np.arange(len(TDAYS)) / 40) * 0.004
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=TDAYS, columns=cols)


def fake_daily(seed=1):
    rng = np.random.default_rng(seed)
    norm = rng.integers(80_000, 120_000, len(CAL)).astype(float)
    rows = []
    for k, topic in enumerate(GD.QUERIES):
        lam = 500 * (1 + 0.5 * np.sin(np.arange(len(CAL)) / (30 + 7 * k)))
        cnt = rng.poisson(lam).astype(float)
        tone = rng.normal(-3, 0.5, len(CAL))
        rows.append(pd.DataFrame({"date": CAL, "topic": topic, "count": cnt, "norm": norm, "tone": tone}))
    return pd.concat(rows, ignore_index=True)


def positions(etf, daily, cfg):
    pf = G.price_features(etf, None)
    gf = G.gdelt_features(daily, etf.index)
    st = G.augmented_stress(pf, gf, cfg)
    vm = regime.vol_managed(etf["SPY"])
    return (vm * regime.risk_scale(st)).rename("w"), st


@pytest.mark.parametrize("cfg", list(G.CONFIGS.values()))
def test_truncation_no_lookahead(cfg):
    etf, daily = fake_etf(), fake_daily()
    w_full, st_full = positions(etf, daily, cfg)
    # GDELT 确实改变了压力分（否则测试没意义）
    st_price = regime.stress_score(G.price_features(etf, None))
    assert (st_full - st_price).abs().max() > 0.01
    for t in CHECK:
        # 第 t 天收盘时可见：价格 ≤ t，GDELT 新闻 ≤ t（当天部分也给它，验证滞后确实不用当天）
        w_cut, st_cut = positions(etf.loc[:t], daily[daily["date"] <= t], cfg)
        assert w_cut.loc[t] == pytest.approx(w_full.loc[t], abs=0, rel=0) or (
            np.isnan(w_cut.loc[t]) and np.isnan(w_full.loc[t]))
        pd.testing.assert_series_equal(st_cut, st_full.loc[:t])
        pd.testing.assert_series_equal(w_cut, w_full.loc[:t])


def test_same_day_news_not_used():
    etf, daily = fake_etf(), fake_daily()
    d = pd.Timestamp("2018-06-13")  # 周三，交易日
    spiked = daily.copy()
    spiked.loc[spiked["date"] == d, "count"] *= 20
    a = G.gdelt_features(daily, etf.index)
    b = G.gdelt_features(spiked, etf.index)
    pd.testing.assert_frame_equal(a.loc[:d], b.loc[:d])        # 当天及以前不受当天新闻影响
    nxt = etf.index[etf.index.get_loc(d) + 1]
    assert b.loc[nxt, "gd_surge"] > a.loc[nxt, "gd_surge"] + 0.5
    assert b.loc[nxt, "gd_breadth"] > a.loc[nxt, "gd_breadth"]


def test_weekend_news_reach_monday():
    etf, daily = fake_etf(), fake_daily()
    sat = pd.Timestamp("2018-06-16")
    spiked = daily.copy()
    spiked.loc[spiked["date"] == sat, "count"] *= 20
    a = G.gdelt_features(daily, etf.index)
    b = G.gdelt_features(spiked, etf.index)
    fri, mon = pd.Timestamp("2018-06-15"), pd.Timestamp("2018-06-18")
    assert a.loc[fri, "gd_surge"] == b.loc[fri, "gd_surge"]
    assert b.loc[mon, "gd_surge"] > a.loc[mon, "gd_surge"]


def test_falls_back_to_price_stress_without_gdelt():
    etf, daily = fake_etf(), fake_daily()
    pf = G.price_features(etf, None)
    gf = G.gdelt_features(daily, etf.index)
    st = G.augmented_stress(pf, gf, G.CONFIGS["A3"])
    base = regime.stress_score(pf)
    early = st.index < pd.Timestamp("2017-01-01")
    pd.testing.assert_series_equal(st[early], base[early], check_names=False)


def test_parse_timeline():
    js = {"timeline": [{"series": "Article Count", "data": [
        {"date": "20170101T000000Z", "value": 10, "norm": 1000},
        {"date": "20170102T000000Z", "value": 12, "norm": 1100}]}]}
    df = GD.parse_timeline(js, "timelinevolraw")
    assert list(df.columns) == ["date", "value", "norm"]
    assert df["date"].iloc[1] == pd.Timestamp("2017-01-02")
    tone = GD.parse_timeline({"timeline": [{"series": "Average Tone", "data": [
        {"date": "20170101T000000Z", "value": -2.5}]}]}, "timelinetone")
    assert list(tone.columns) == ["date", "value"]
    assert GD.parse_timeline({}, "timelinetone").empty


def test_query_list_is_generic_and_fixed():
    assert list(GD.QUERIES) == ["pandemic", "war", "trade", "recession", "financial", "terror", "disaster",
                                "emergency"]
    text = " ".join(GD.QUERIES.values()).lower()
    for banned in ["covid", "coronavirus", "wuhan", "sars", "china", "ukraine", "russia", "trump", "brexit",
                   "lehman", "svb", "silicon valley"]:
        assert banned not in text
    assert GD.FETCH_END <= pd.Timestamp("2022-12-31")


def test_first_cross():
    idx = pd.bdate_range("2018-01-01", periods=60)
    s = pd.Series(0.3, index=idx)
    s.iloc[30:] = 0.7
    pk, tr = idx[35], idx[50]
    assert G.first_cross(s, pk, tr) == idx[30]
    ew = G.early_warning({"x": s}, {"e": (str(pk.date()), str(tr.date()))})
    assert ew.loc[0, "x 相对高点(交易日)"] == -5
