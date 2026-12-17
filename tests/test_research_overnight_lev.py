"""overnight_lev：截断测试（无前视）、日历时间拖累、合成序列与收益计算的手算核对。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.research import overnight_lev as O


def _toy(n=700, seed=0, start="2003-01-01"):
    """合成的 SPY/QQQ/杠杆 ETF 开收盘面板（不读磁盘），足够长以覆盖 200 日均线与波动预热。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    out = {"open": {}, "close": {}}
    for tk in ["SPY", "QQQ", "SSO", "UPRO", "QLD", "TQQQ"]:
        on = rng.normal(0.0003, 0.006, n)
        idr = rng.normal(0.0, 0.009, n)
        c = 100 * np.cumprod((1 + on) * (1 + idr))
        o = c / (1 + idr)
        out["open"][tk], out["close"][tk] = o, c
    w = {k: pd.DataFrame(v, index=idx) for k, v in out.items()}
    for tk in ["UPRO", "TQQQ"]:          # 真实 ETF 后来才上市：前半段缺失 → 用合成
        w["open"].loc[: idx[350], tk] = np.nan
        w["close"].loc[: idx[350], tk] = np.nan
    w["rf_pct"] = pd.Series(2.0, index=idx)
    return w


def _trunc(w, t):
    return {k: v.loc[:t] for k, v in w.items()}


@pytest.mark.parametrize("cfg", O.CANDIDATES, ids=lambda c: c.name)
def test_truncation_positions(cfg, monkeypatch):
    w = _toy()
    monkeypatch.setattr(O, "S_START", w["close"].index[260])
    monkeypatch.setattr(O, "N_START", w["close"].index[300])
    full_on, _ = O.positions(w, cfg)
    for t in [w["close"].index[420], w["close"].index[555], w["close"].index[-2]]:
        cut_on, _ = O.positions(_trunc(w, t), cfg)
        common = cut_on.index
        pd.testing.assert_frame_equal(cut_on, full_on.loc[common, cut_on.columns], check_exact=True)


@pytest.mark.parametrize("cfg", O.CANDIDATES, ids=lambda c: c.name)
def test_truncation_returns(cfg, monkeypatch):
    """t 日的策略收益只依赖 ≤ t 的数据（隔夜仓位在 t−1 收盘前决定；收盘调仓成本记在 t 日需要 t+1 的仓位，
    而 t+1 的隔夜仓位只用 ≤ t−1 的数据，所以截断到 t 后 t 日以前的净收益完全相同；t 日本身因缺少 t+1 行而不比较）。"""
    w = _toy()
    monkeypatch.setattr(O, "S_START", w["close"].index[260])
    monkeypatch.setattr(O, "N_START", w["close"].index[300])
    full = O.run(w, cfg, 1.0)["net"]
    t = w["close"].index[500]
    cut = O.run(_trunc(w, t), cfg, 1.0)["net"]
    pd.testing.assert_series_equal(cut.iloc[:-1], full.loc[cut.index[:-1]], check_exact=True)


def test_future_shock_does_not_change_past_positions(monkeypatch):
    """把 t 之后的价格改得面目全非，t 及以前的仓位不变（信号只用 t−2 及以前）。"""
    w = _toy()
    t = w["close"].index[480]
    w2 = {k: v.copy() for k, v in w.items()}
    for k in ["open", "close"]:
        w2[k].loc[w2[k].index > t] *= 0.5
    for cfg in O.CANDIDATES:
        a, _ = O.positions(w, cfg)
        b, _ = O.positions(w2, cfg)
        pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t], check_exact=True)
        # 决定 t+1 隔夜仓位（t 收盘买入）的信息截至 t−1：t+1 行也不受 t 之后的冲击影响
        nxt = w["close"].index[481]
        pd.testing.assert_series_equal(a.loc[nxt], b.loc[nxt], check_exact=True)


def test_calendar_hours():
    idx = pd.DatetimeIndex(["2019-01-03", "2019-01-04", "2019-01-07", "2019-01-08"])   # 周四、周五、周一、周二
    days, h_on, h_id = O.calendar_hours(idx)
    assert list(days.iloc[1:]) == [1, 3, 1]
    assert list(h_on.iloc[1:]) == [17.5, 65.5, 17.5]
    assert (h_id == 6.5).all()
    # 提前收盘日（感恩节次日 13:00 收盘）：当天日内 3.5 小时，之后的隔夜多 3 小时
    idx2 = pd.DatetimeIndex(["2019-11-27", "2019-11-29", "2019-12-02"])
    d2, on2, id2 = O.calendar_hours(idx2)
    assert id2.loc["2019-11-29"] == 3.5 and on2.loc["2019-12-02"] == 3 * 24 - 6.5 + 3


def test_synthetic_hand_calc():
    idx = pd.DatetimeIndex(["2019-01-04", "2019-01-07"])
    u = {"on": pd.Series([np.nan, 0.01], idx), "cc": pd.Series([np.nan, 0.02], idx),
         "id": pd.Series([np.nan, 1.02 / 1.01 - 1], idx)}
    rf = pd.Series([2.0, 2.0], idx)
    s = O.synthetic(u, rf, 3)
    a = 2 * (0.02 + 0.005) + 0.0095
    assert s["on"].iloc[1] == pytest.approx(0.03 - a * 65.5 / 8760)
    assert s["cc"].iloc[1] == pytest.approx(0.06 - a * 3 / 365)
    assert (1 + s["on"].iloc[1]) * (1 + s["id"].iloc[1]) == pytest.approx(1 + s["cc"].iloc[1])


def test_overnight_only_return_hand_calc():
    """1× 只持隔夜、零成本：每天收益 = 隔夜收益；成本：每天开盘卖 + 收盘买各 1 倍净值。"""
    idx = pd.bdate_range("2019-01-01", periods=5)
    close = pd.Series([100, 101, 102, 101, 103.0], idx)
    open_ = pd.Series([100, 100.5, 101.5, 101.8, 102.0], idx)
    w = {"open": pd.DataFrame({"SPY": open_}), "close": pd.DataFrame({"SPY": close}),
         "rf_pct": pd.Series(0.0, idx)}
    w_on = pd.DataFrame({"S1": 1.0}, index=idx)
    res = O.simulate(w, w_on, w_on * 0, cost_bps=0.0)
    exp = open_ / close.shift(1) - 1
    np.testing.assert_allclose(res["net"].iloc[1:], exp.iloc[1:])
    res2 = O.simulate(w, w_on, w_on * 0, cost_bps=1.0)
    np.testing.assert_allclose((res["net"] - res2["net"]).iloc[1:-1], 2e-4)


def test_long_only_and_weight_cap():
    w = _toy()
    for cfg in O.CANDIDATES:
        on, idp = O.positions(w, cfg)
        assert (on >= 0).all().all() and (on.sum(axis=1) <= 1 + 1e-12).all()
        assert (idp == 0).all().all()


def test_truncation_real_data():
    """真实数据：截至 2008-06-30 与截至 2019-12-31 两次计算，2008-06-30 及以前的隔夜仓位完全相同。"""
    from quant.data import storage
    from quant.research.overnight_lev_data import NAME, RF_NAME, load_wide
    if not (storage.exists(NAME) and storage.exists(RF_NAME)):
        pytest.skip("缺少 overnight_lev 数据")
    full, part = load_wide("2019-12-31"), load_wide("2008-06-30")
    for cfg in O.CANDIDATES:
        a, _ = O.positions(full, cfg)
        b, _ = O.positions(part, cfg)
        pd.testing.assert_frame_equal(b, a.loc[b.index, b.columns], check_exact=True)
        ra = O.run(full, cfg, 1.0, end="2019-12-31")["net"]
        rb = O.run(part, cfg, 1.0, end="2008-06-30")["net"]
        pd.testing.assert_series_equal(rb.iloc[:-1], ra.loc[rb.index[:-1]], check_exact=True)
