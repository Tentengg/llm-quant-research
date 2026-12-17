"""earn_premium（财报公告溢价）研究的测试：反应日规则、预测日、持仓窗口、截断测试（无未来函数）。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import earn_premium as EP

CAL = pd.bdate_range("2015-01-01", "2019-12-31")


def _earn(rows):
    df = pd.DataFrame(rows, columns=["ticker", "announce_ts"])
    df["announce_ts"] = pd.to_datetime(df["announce_ts"])
    df["announce_date"] = df["announce_ts"].dt.normalize()
    return df


def test_reaction_day_rules():
    e = _earn([("A", "2018-03-06 07:00"), ("B", "2018-03-06 16:05"), ("C", "2018-03-09 17:00"),
               ("D", "2018-03-10 08:00"), ("E", "2018-03-06 12:00")])
    rx = EP.reaction_days(e, CAL).set_index("ticker")["R"]
    assert rx["A"] == pd.Timestamp("2018-03-06")       # 盘前 → 当天
    assert rx["B"] == pd.Timestamp("2018-03-07")       # 盘后 → 下一个交易日
    assert rx["C"] == pd.Timestamp("2018-03-12")       # 周五盘后 → 周一
    assert rx["D"] == pd.Timestamp("2018-03-12")       # 周六 → 周一
    assert rx["E"] == pd.Timestamp("2018-03-06")       # 盘中 → 当天


def test_forecast_is_52_weeks_later():
    rx = EP.reaction_days(_earn([("A", "2017-04-25 07:00")]), CAL)
    fc = EP.forecasts(rx, CAL)
    assert fc["P"].iloc[0] == pd.Timestamp("2018-04-24")     # 364 天 = 同一星期几
    assert fc["src_R"].iloc[0] == pd.Timestamp("2017-04-25")


def _act(rows, cfg):
    e = _earn(rows)
    rx = EP.reaction_days(e, CAL)
    fc = EP.forecasts(rx, CAL)
    return EP.active_matrix(rx, fc, CAL, ["A"], cfg)["A"]


def test_fixed_window_timing():
    # 预测 P = 2018-04-24（周二）。k=2, m=1：第 P−3 行（04-19）发出信号，04-20 开盘买入；最后一行 P−1（04-23）
    # —— 持有 04-20、04-23、04-24 三天的收益，04-25 开盘卖出。
    a = _act([("A", "2017-04-25 07:00")], EP.EPConfig(2, 1, "fixed"))
    on = a[a].index
    assert list(on) == list(pd.to_datetime(["2018-04-19", "2018-04-20", "2018-04-23"]))


def test_adaptive_exit_follows_actual_date():
    cfg = EP.EPConfig(2, 1, "adaptive")
    # 实际公告晚了一周（2018-05-01 盘前）：最后持有行 04-30（持有 05-01 全天，05-02 开盘卖出）
    a = _act([("A", "2017-04-25 07:00"), ("A", "2018-05-01 07:00")], cfg).loc[:"2018-12-31"]
    on = a[a].index
    assert on.min() == pd.Timestamp("2018-04-19") and on.max() == pd.Timestamp("2018-04-30")
    # 实际公告在进场之前（提前两周）：不进场
    a = _act([("A", "2017-04-25 07:00"), ("A", "2018-04-10 07:00")], cfg)
    assert not a.loc["2018-04-11":"2018-05-31"].any()
    # 实际公告恰在预测日：与固定窗口相同
    a = _act([("A", "2017-04-25 07:00"), ("A", "2018-04-24 07:00")], cfg).loc[:"2018-12-31"]
    assert list(a[a].index) == list(pd.to_datetime(["2018-04-19", "2018-04-20", "2018-04-23"]))


def _fake(seed=0, n=40):
    rng = np.random.default_rng(seed)
    tick = [f"S{i}" for i in range(n)]
    rows = []
    for i, t in enumerate(tick):
        base = pd.Timestamp("2015-01-20") + pd.Timedelta(days=int(rng.integers(0, 30)))
        for q in range(20):
            d = base + pd.Timedelta(days=91 * q + int(rng.integers(-6, 7)))
            hr = 7 if rng.random() < 0.5 else 16
            rows.append((t, d + pd.Timedelta(hours=hr)))
    earn = _earn(rows)
    r = rng.normal(0.0003, 0.015, size=(len(CAL), n))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=CAL, columns=tick)
    close.iloc[:200, 0] = np.nan
    mkt = pd.Series(rng.normal(0.0003, 0.01, len(CAL)), index=CAL)
    mem = pd.DataFrame(True, index=CAL, columns=tick)
    mem.iloc[600:, :5] = False
    return earn, close, mkt, mem


@pytest.mark.parametrize("cfg", [EP.EPConfig(2, 1, "fixed"), EP.EPConfig(5, 2, "fixed"),
                                 EP.EPConfig(2, 1, "adaptive"), EP.EPConfig(5, 2, "adaptive")])
@pytest.mark.parametrize("mode", ["hedged", "long"])
def test_truncation_no_lookahead(cfg, mode):
    """截至 t 的数据（行情、成分、财报都截断；交易日历是事先公布的日程，不截断）算出的第 t 行仓位
    必须与用全部数据算出的完全相同。"""
    earn, close, mkt, mem = _fake()
    def run(cut):
        c = close.loc[:cut]
        elig = mem.loc[:cut] & c.notna()
        beta = EP.rolling_beta(c.pct_change(fill_method=None), mkt.loc[:cut])
        e = earn[earn["announce_date"] <= cut]
        return EP.build(e, CAL, elig, beta, cfg, mode)
    full = run(CAL[-1])
    assert (full.drop(columns="SPY") != 0).any(axis=None)
    checked = 0
    for t in CAL[[400, 555, 700, 801, 950, 1100]]:
        cut = run(t)
        a = cut.loc[t]
        b = full.loc[t].reindex(a.index.union(full.columns)).fillna(0.0)
        a = a.reindex(b.index).fillna(0.0)
        pd.testing.assert_series_equal(a, b, check_names=False, atol=1e-12)
        checked += int((a.drop("SPY") != 0).sum())
    assert checked > 0


def test_beta_rolling_no_lookahead():
    earn, close, mkt, mem = _fake(seed=3)
    ret = close.pct_change(fill_method=None)
    full = EP.rolling_beta(ret, mkt)
    t = CAL[700]
    cut = EP.rolling_beta(ret.loc[:t], mkt.loc[:t])
    pd.testing.assert_series_equal(cut.loc[t], full.loc[t], check_names=False)
