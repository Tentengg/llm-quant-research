"""fear_contra 截断测试（含发布滞后）与口径测试。用合成数据，不依赖本地行情/指数文件。"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quant.research import fear_contra as FC


def _data(seed: int = 0, start: str = "2000-01-03", end: str = "2006-12-29") -> dict:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n = len(cal)
    # 带几段"恐慌"的价格：波动率随机切换，制造回撤
    vol = np.where(rng.random(n) < 0.15, 0.03, 0.01)
    r = rng.normal(0.0003, 1.0, n) * vol
    gspc = 1000 * np.exp(np.cumsum(r))
    close = pd.DataFrame({"^GSPC": gspc, "^SP500TR": gspc * np.exp(np.arange(n) * 0.02 / 252)}, index=cal)
    close["SPY"] = close["^SP500TR"] * 0.1
    close["SSO"] = np.nan
    close.loc[cal >= "2003-06-02", "SSO"] = 50 * np.exp(np.cumsum(2 * r[cal >= "2003-06-02"]))
    close["UPRO"] = np.nan
    close["QQQ"] = gspc * 0.05
    close["^NDX"] = gspc * 2
    close["^VIX"] = 15 * np.exp(pd.Series(np.abs(r)).rolling(10, min_periods=1).mean().to_numpy() * 40)
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=400), end, freq="D")
    m = len(days)
    shock = pd.Series(rng.random(m) < 0.01).astype(float).rolling(20, min_periods=1).sum().to_numpy()
    epu = 100 * np.exp(rng.normal(0, 0.4, m) + 0.8 * shock)
    gpr = 100 * np.exp(rng.normal(0, 0.5, m) + 0.6 * np.roll(shock, 30))
    sent = pd.Series(rng.normal(0, 0.05, m) - 0.1 * shock).rolling(7, min_periods=1).mean().to_numpy()
    news = pd.Series(sent, index=days).drop(days[rng.random(m) < 0.05])     # 情绪指数有缺日
    tb = pd.Series(2.0 + np.sin(np.arange(n) / 300), index=cal)
    return {"close": close, "idx": {"EPU": pd.Series(epu, index=days), "GPRD": pd.Series(gpr, index=days),
                                    "NEWS_SENT": news}, "tb": tb}


def _cut(d: dict, t) -> dict:
    t = pd.Timestamp(t)
    return {"close": d["close"].loc[:t], "idx": {k: v.loc[:t] for k, v in d["idx"].items()}, "tb": d["tb"].loc[:t]}


CFGS = FC.grid() + [replace(FC.grid()[6], lag=1), replace(FC.grid()[4], lag=10)]
CUTS = ["2002-03-15", "2004-07-30", "2006-02-14"]


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.name)
def test_truncation_states_and_weights_identical(cfg):
    d = _data()
    full_st = FC.states(d, cfg)
    full_w = FC.target_weights(full_st, cfg)
    assert full_st.loc["2002-01-01":].notna().all()
    assert (full_st.loc["2002-01-01":] != "N").any()                     # 测试数据里确实有 R/F 状态
    for t in CUTS:
        cut_st = FC.states(_cut(d, t), cfg)
        pd.testing.assert_series_equal(cut_st, full_st.loc[:t], check_names=False)
        pd.testing.assert_frame_equal(FC.target_weights(cut_st, cfg), full_w.loc[:t])


@pytest.mark.parametrize("lag", [1, 5, 10])
@pytest.mark.parametrize("source", ["EPU", "GPR", "NEWS", "COMBO"])
def test_publication_lag(source, lag):
    """t 日的状态只能用观测日期 ≤ 交易日 t−lag 的指数值：把更晚的观测改得面目全非，t 日状态不变。"""
    d = _data(seed=1)
    cfg = FC.Config(source=source, lev=3, lag=lag)
    cal = d["close"].index
    base = FC.states(d, cfg)
    for t in ["2003-03-14", "2005-09-30"]:
        pos = cal.get_loc(pd.Timestamp(t))
        cutoff = cal[pos - lag]
        bumped = {**d, "idx": {k: v.where(v.index <= cutoff, v * 0 + (v.max() * 50 if k != "NEWS_SENT" else -5.0))
                              for k, v in d["idx"].items()}}
        st = FC.states(bumped, cfg)
        pd.testing.assert_series_equal(st.loc[:t], base.loc[:t], check_names=False)
    # 反过来：滞后正好够的那一天的观测必须能影响信号（说明没有多滞后、也没用错日期）
    f = FC.fear_obs(d, "EPU")
    s7 = FC.to_trading(FC.smooth(f, "7D"), cal, lag)
    t = pd.Timestamp("2004-06-15")
    pos = cal.get_loc(t)
    assert s7.loc[t] == pytest.approx(FC.smooth(f, "7D").loc[:cal[pos - lag]].iloc[-1])


def test_to_trading_weekend_mapping():
    cal = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])   # 周五、周一、周二、周三
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.DatetimeIndex(["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"]))
    out = FC.to_trading(s, cal, lag=1)
    assert np.isnan(out.loc["2024-01-05"])
    assert out.loc["2024-01-08"] == 1.0                    # 周五的观测周一可用
    assert out.loc["2024-01-09"] == 4.0                    # 周六、周日、周一的观测都映射到周一 → 周二可用，取最新
    assert out.loc["2024-01-10"] == 4.0


def test_simulate_timing_and_costs():
    """t 日目标在 t+1 日收盘成交，t+2 日起承担收益；成本 = bps × |Δw|。"""
    cal = pd.bdate_range("2021-01-04", periods=6)
    rets = pd.DataFrame({"SPY1": [0, 0.01, 0.02, 0.03, 0.04, 0.05], "SPX2": 0.0, "SPX3": [0, 0.1, 0.2, 0.3, 0.4, 0.5],
                         "CASH": 0.0}, index=cal)
    tw = pd.DataFrame(0.0, index=cal, columns=list(FC.ASSETS))
    tw["SPY1"] = 1.0
    tw.iloc[2:, 0] = 0.0
    tw.iloc[2:, 2] = 1.0                                   # 第 3 天收盘信号切到 3×
    res = FC.simulate(tw, rets, cost_spy_bps=2.0, cost_lev_bps=5.0)
    r = res["returns"]
    assert r.index[0] == cal[1]                            # 第 1 天的目标第 2 天收盘才成交
    assert r.iloc[0] == pytest.approx((1 + 0.0) * (1 - 0.0002) - 1)          # 建仓只付 SPY 成本
    assert r.iloc[1] == pytest.approx(0.02)                # 第 3 天收盘出新信号，当天不成交
    assert r.iloc[2] == pytest.approx((1 + 0.03) * (1 - 0.0002 - 0.0005) - 1)  # 第 4 天赚 SPY，收盘卖 SPY、买 3×
    assert r.iloc[3] == pytest.approx(0.4)                 # 第 5 天才赚 3× 品种的收益
    assert (res["weights"] >= 0).all().all() and (res["weights"].sum(axis=1) <= 1 + 1e-12).all()


def test_synthetic_leverage_formula():
    d = _data()
    rets = FC.asset_returns(d, real=False)
    cal = d["close"].index
    i = cal.get_loc(pd.Timestamp("2004-03-08"))            # 周一：Δ天 = 3
    tr = d["close"]["^SP500TR"].iloc[i] / d["close"]["^SP500TR"].iloc[i - 1] - 1
    tb = d["tb"].iloc[i - 1] / 100
    exp3 = 3 * tr - 2 * (tb + 0.005) * 3 / 365 - 0.0095 * 3 / 365
    assert rets["SPX3"].iloc[i] == pytest.approx(exp3)
    assert rets["CASH"].iloc[i] == pytest.approx(tb * 3 / 365)
    real = FC.asset_returns(d, real=True)
    j = cal.get_loc(pd.Timestamp("2004-03-09"))
    assert real["SPX2"].iloc[j] == pytest.approx(d["close"]["SSO"].iloc[j] / d["close"]["SSO"].iloc[j - 1] - 1)


def test_long_only_one_instrument():
    d = _data()
    for cfg in FC.grid():
        w = FC.target_weights(FC.states(d, cfg), cfg).dropna()
        assert (w >= 0).all().all()
        assert np.allclose(w.sum(axis=1), 1.0) or cfg.x_rise == 0     # 每天 100% 一个品种（R 状态可为现金）
        assert (w.sum(axis=1) <= 1 + 1e-12).all()


def test_holdout_refuses_without_dev_pass(tmp_path, monkeypatch):
    from quant.research import fear_contra_run as R
    monkeypatch.setattr(R, "OUT", tmp_path)
    monkeypatch.setattr(R, "LOCK", tmp_path / "HOLDOUT_DONE.json")
    monkeypatch.setattr(R, "PREREG", tmp_path / "prereg.md")
    (tmp_path / "prereg.md").write_text("x", encoding="utf-8")
    (tmp_path / "dev_final.json").write_text(json.dumps({"开发期门槛": {"通过": False}}), encoding="utf-8")
    with pytest.raises(PermissionError):
        R.holdout()
    assert not (tmp_path / "HOLDOUT_DONE.json").exists()
    (tmp_path / "HOLDOUT_DONE.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        R.holdout()


def test_truncation_real_data():
    """真实数据：用截至 t 的数据（D.load(t)，指数按观测日期截断）与截至 2019-12-31 的数据，t 及以前的状态完全相同。"""
    from quant.data import storage
    from quant.research import fear_contra_data as D
    if not (storage.exists(D.PX_NAME) and storage.exists(D.IDX_NAME) and storage.exists(D.RF_NAME)):
        pytest.skip("本地没有 fear_contra 数据")
    full = D.load("2019-12-31")
    for cfg in [FC.Config(source="EPU", lev=2), FC.Config(source="COMBO", lev=3, lag=1), FC.Config(source="VIX", lev=3)]:
        st_full = FC.states(full, cfg)
        for t in ["2001-09-21", "2008-10-10"]:
            st_cut = FC.states(D.load(t), cfg)
            pd.testing.assert_series_equal(st_cut, st_full.loc[:t], check_names=False)
