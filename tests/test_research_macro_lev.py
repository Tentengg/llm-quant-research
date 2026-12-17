"""macro_lev 截断测试、发布滞后测试、成交时点/成本测试、合成杠杆公式测试。

合成数据部分不依赖本地数据文件；最后一个测试用本地真实数据（只用 ≤2019 的数据），没有数据文件时跳过。
"""
import numpy as np
import pandas as pd
import pytest

from quant.research import macro_lev as ML


# ---------------------------------------------------------------- 合成输入
def _fake_inputs(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("1985-01-01", "1999-12-31")
    gspc = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, len(cal)))), index=cal)
    months = pd.date_range("1983-01-01", "1999-12-01", freq="MS")
    tb3 = pd.Series(5 + np.cumsum(rng.normal(0, 0.25, len(months))), index=months).clip(lower=0.1)
    aaa = pd.Series(8 + np.cumsum(rng.normal(0, 0.1, len(months))), index=months)
    baa = aaa + (1 + np.abs(np.cumsum(rng.normal(0, 0.05, len(months)))))
    gs10 = tb3 + 1.5
    dtb3 = tb3.reindex(cal, method="ffill")
    dgs10 = gs10.reindex(cal, method="ffill") + rng.normal(0, 0.02, len(cal))
    # 失业率实时版本：每月第一个周五发布上月数据；每年 2 月的版本把过去 12 个月整体修订 ±0.1
    true_u = pd.Series(6 + np.cumsum(rng.normal(0, 0.12, len(months))), index=months).round(1)
    rows = []
    for d in ML.D.decision_dates(cal):
        # 版本日 = 决策日；包含所有"发布日 ≤ d"的月份：月份 m 在 m+1 月第一个周五发布
        rel = [m for m in months if (m + pd.DateOffset(months=1) + pd.offsets.Week(weekday=4)) <= d]
        for m in rel:
            v = true_u[m] + (0.1 if (d.month >= 2 and m.year == d.year - 1) else 0.0)
            rows.append((d, m, v))
    vint = pd.DataFrame(rows, columns=["vintage_date", "obs_date", "value"])
    sptr = gspc.pct_change(fill_method=None) + 0.03 / 252
    inp = {"fred": {"TB3MS": tb3, "AAA": aaa, "BAA": baa, "GS10": gs10, "DTB3": dtb3, "DGS10": dgs10},
           "vint": vint, "gspc": gspc, "cal": cal, "sptr": sptr}
    inp["assets"] = ML.asset_returns(inp)
    return inp


def _truncate(inp: dict, t) -> dict:
    t = pd.Timestamp(t)
    out = {"fred": {k: v.loc[:t] for k, v in inp["fred"].items()},
           "vint": inp["vint"][inp["vint"]["vintage_date"] <= t],
           "gspc": inp["gspc"].loc[:t], "cal": inp["cal"][inp["cal"] <= t], "sptr": inp["sptr"].loc[:t]}
    out["assets"] = ML.asset_returns(out)
    return out


FIRST = pd.Timestamp("1986-03-31")


@pytest.mark.parametrize("t", ["1991-06-28", "1994-11-15", "1998-01-30"])
def test_truncation_targets_and_returns_identical(t):
    full = _fake_inputs()
    cut = _truncate(full, t)
    dates_full = ML.decision_dates(full["cal"], first=FIRST)        # 调仓日程按交易日历事先固定
    dates_cut = dates_full[dates_full <= pd.Timestamp(t)]
    st_full = ML.macro_state(full, dates_full)
    st_cut = ML.macro_state(cut, dates_cut)
    cols = ["u_last", "u_ma12", "u_avg3", "c_last", "c_ma12", "c_avg3", "t_last", "t_ma12", "t_avg3", "px", "sma"]
    pd.testing.assert_frame_equal(st_cut[cols], st_full.loc[dates_cut, cols])
    for cfg in ML.grid():
        a = ML.targets(st_cut, cfg)
        b = ML.targets(st_full, cfg).loc[dates_cut]
        pd.testing.assert_series_equal(a, b, check_names=False)
        ra = ML.simulate(cut["assets"], a)["returns"]
        rb = ML.simulate(full["assets"], ML.targets(st_full, cfg))["returns"].loc[:t]
        pd.testing.assert_series_equal(ra, rb, check_names=False)


def test_future_data_does_not_change_past_state():
    """把 t 之后的所有数据（价格、利率、利差、失业率新版本）改得面目全非，t 及以前的状态不变。"""
    full = _fake_inputs()
    t = pd.Timestamp("1993-06-30")
    bump = {k: v.where(v.index <= t, v * 3 + 7) for k, v in full["fred"].items()}
    vint = full["vint"].copy()
    vint.loc[vint["vintage_date"] > t, "value"] += 5.0
    alt = {"fred": bump, "vint": vint, "gspc": full["gspc"].where(full["gspc"].index <= t, 1.0),
           "cal": full["cal"], "sptr": full["sptr"]}
    dates = ML.decision_dates(full["cal"], first=FIRST)
    a = ML.macro_state(full, dates).loc[:t]
    b = ML.macro_state(alt, dates).loc[:t]
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- 发布滞后
def test_unrate_uses_vintage_and_40_day_lag():
    # 版本 1：1990-01-31 发布，含 1989-12（正常发布）和 1990-01（同月提前发布，40 天规则必须剔除）
    vint = pd.DataFrame({"vintage_date": pd.to_datetime(["1990-01-31"] * 13 + ["1990-02-28"] * 14),
                         "obs_date": list(pd.date_range("1989-01-01", "1990-01-01", freq="MS"))
                         + list(pd.date_range("1989-01-01", "1990-02-01", freq="MS")),
                         "value": [5.0] * 11 + [6.0, 9.9] + [5.1] * 11 + [6.1, 7.0, 9.9]})
    dates = pd.DatetimeIndex(["1990-01-30", "1990-01-31", "1990-02-28"])
    st = ML.unrate_state(vint, dates)
    assert np.isnan(st.loc["1990-01-30", "u_last"])                 # 版本日之前：什么都没有
    assert st.loc["1990-01-31", "u_obs"] == pd.Timestamp("1989-12-01")  # 1990-01 观测离 1-31 不足 40 天 → 不用
    assert st.loc["1990-01-31", "u_last"] == 6.0
    # 2-28：用 2-28 版本（修订后的历史），1990-01 + 40 天 = 2-10 ≤ 2-28 可用；1990-02 不可用
    assert st.loc["1990-02-28", "u_obs"] == pd.Timestamp("1990-01-01")
    assert st.loc["1990-02-28", "u_last"] == 7.0
    assert st.loc["1990-02-28", "u_ma12"] == pytest.approx((5.1 * 10 + 6.1 + 7.0) / 12)


def test_monthly_market_series_lag():
    s = pd.Series([1.0, 2.0, 30.0], index=pd.to_datetime(["2019-09-01", "2019-10-01", "2019-11-01"]))
    dates = pd.DatetimeIndex(["2019-11-29", "2019-12-06", "2019-12-09", "2019-12-31"])
    st = ML.monthly_state(s, dates, prefix="x")
    assert st.loc["2019-11-29", "x_last"] == 2.0     # 10 月均值 11-08 起可用；11 月均值还不能用
    assert st.loc["2019-12-06", "x_last"] == 2.0     # 11 月均值要到 12-08
    assert st.loc["2019-12-09", "x_last"] == 30.0
    assert st.loc["2019-12-31", "x_ma12"] == pytest.approx(11.0)


def test_price_filter_uses_month_end_closes_up_to_d():
    cal = pd.bdate_range("2000-01-03", "2001-03-30")
    px = pd.Series(np.arange(len(cal), dtype=float) + 100, index=cal)
    dates = ML.D.decision_dates(cal)
    st = ML.price_state(px, dates)
    d = dates[10]
    assert st.loc[d, "sma"] == pytest.approx(px.reindex(dates[1:11]).mean())
    assert bool(st.loc[d, "P"])


# ---------------------------------------------------------------- 成交时点、成本、合成公式
def test_execution_next_close_and_costs():
    cal = pd.bdate_range("2020-01-06", periods=6)          # 周一 – 下周一
    assets = pd.DataFrame(0.0, index=cal, columns=ML.ASSETS + ["LEV3", "RF"])
    assets["LEV"] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    assets["CASH"] = 0.001
    tgt = pd.Series(["LEV"], index=[cal[1]])                # 周二收盘出信号
    res = ML.simulate(assets, tgt, ML.COSTS_MAIN)
    r = res["returns"]
    assert r.iloc[2] == pytest.approx((1 + 0.001) * (1 - 7e-4) - 1)   # 周三：仍持现金，收盘换仓付 2bp + 5bp
    assert r.iloc[3] == pytest.approx(0.04)                             # 周四起才赚 LEV 的收益
    assert list(res["held"]) == ["CASH", "CASH", "CASH", "LEV", "LEV", "LEV"]


def test_synthetic_leverage_formula():
    cal = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])   # 周五 → 周一 跨 3 个日历日
    inp = {"cal": cal, "sptr": pd.Series([np.nan, 0.01, -0.02], index=cal),
           "fred": {"DTB3": pd.Series(2.0, index=cal), "DGS10": pd.Series(3.0, index=cal),
                    "GS10": pd.Series([3.0], index=pd.DatetimeIndex(["2019-12-01"]))}}
    a = ML.asset_returns(inp)
    assert a.loc["2020-01-03", "LEV"] == pytest.approx(2 * 0.01 - (0.02 + 0.005 + 0.0095) / 365)
    assert a.loc["2020-01-06", "LEV"] == pytest.approx(2 * -0.02 - (0.02 + 0.005 + 0.0095) * 3 / 365)
    assert a.loc["2020-01-06", "LEV3"] == pytest.approx(3 * -0.02 - (2 * (0.02 + 0.005) + 0.0095) * 3 / 365)
    assert a.loc["2020-01-06", "CASH"] == pytest.approx((0.02 - 0.001) * 3 / 365)
    assert a.loc["2020-01-06", "BOND"] == pytest.approx(0.03 * 3 / 365 - 0.0015 * 3 / 365)   # 收益率不变：只有票息


def test_par_bond_price_change():
    y = pd.Series([4.0, 5.0])
    r = ML.par_bond_return(y, pd.Series([1.0, 1.0]))
    h = 0.025
    price = 0.02 * (1 - (1 + h) ** -20) / h + (1 + h) ** -20
    assert r.iloc[1] == pytest.approx(price - 1 + 0.04 / 365)
    assert -0.09 < price - 1 < -0.07                          # 10 年平价债收益率 +1pp ≈ −7.8%


def test_long_only_single_asset():
    inp = _fake_inputs(1)
    dates = ML.decision_dates(inp["cal"], first=FIRST)
    st = ML.macro_state(inp, dates)
    for cfg in ML.grid():
        tg = ML.targets(st, cfg)
        assert set(tg.unique()) <= set(ML.ASSETS)               # 每个时点只持有一只多头资产，权重 1，无杠杆借款
        if cfg.tcap:
            assert not ((tg == "LEV") & st["T3"]).any()       # 加息周期不持有 2×


# ---------------------------------------------------------------- 真实数据（≤2019）截断测试
def _have_data() -> bool:
    from quant.data import storage
    return all(storage.exists(n) for n in [ML.D.YAHOO_NAME, ML.D.FRED_NAME, ML.D.ALFRED_NAME, ML.D.SHILLER_NAME])


@pytest.mark.skipif(not _have_data(), reason="本地没有 macro_lev 数据文件")
def test_truncation_real_data():
    full = ML.build_inputs(ML.DEV_END)
    dates_full = ML.decision_dates(full["cal"])
    st_full = ML.macro_state(full, dates_full)
    for t in ["1987-10-30", "2001-06-29", "2008-09-30"]:
        cut = ML.build_inputs(t)
        dates_cut = dates_full[dates_full <= pd.Timestamp(t)]
        st_cut = ML.macro_state(cut, dates_cut)
        for cfg in ML.grid():
            pd.testing.assert_series_equal(ML.targets(st_cut, cfg), ML.targets(st_full, cfg).loc[dates_cut],
                                           check_names=False)
        cfg = ML.grid()[-1]
        ra = ML.simulate(cut["assets"], ML.targets(st_cut, cfg))["returns"]
        rb = ML.simulate(full["assets"], ML.targets(st_full, cfg))["returns"].loc[:t]
        pd.testing.assert_series_equal(ra, rb, check_names=False)
