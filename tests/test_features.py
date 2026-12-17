"""个股特征的防未来函数测试。"""
import numpy as np
import pandas as pd
import pytest

from quant.backtest.data import Panel
from quant.features.stock_features import EARN_WINDOW, earnings_features, forward_label

DATES = pd.bdate_range("2015-01-01", periods=300)


def _panel(n=4, seed=0):
    rng = np.random.default_rng(seed)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(DATES), n)), axis=0)),
                      index=DATES, columns=[f"S{i}" for i in range(n)])
    return Panel(open=px * 0.999, close=px, close_raw=px, dollar_volume=px * 1e6,
                 rf_annual_pct=pd.Series(0.0, index=DATES))


def _earn():
    return pd.DataFrame({
        "ticker": ["S0", "S0", "S1"],
        "announce_date": [DATES[50], DATES[120], DATES[200] + pd.Timedelta(days=1)],  # 最后一条落在周末/非交易日也要能处理
        "surprise_pct": [12.0, -5.0, 300.0],
    })


def test_earnings_signal_starts_day_after_announcement():
    p = _panel()
    f = earnings_features(p, _earn(), p.close["S3"])
    sue = f["sue"]["S0"]
    assert np.isnan(sue.loc[DATES[50]])              # 公告当天不可用
    assert sue.loc[DATES[51]] == 12.0                # 下一个交易日起可用
    assert sue.loc[DATES[51 + EARN_WINDOW - 1]] == 12.0
    assert sue.loc[DATES[121]] == -5.0               # 新公告覆盖旧公告
    assert f["sue"]["S1"].max() == 100.0             # 极端值截断


def test_earnings_features_have_no_lookahead():
    p = _panel()
    full = earnings_features(p, _earn(), p.close["S3"])
    for t in [DATES[51], DATES[121], DATES[202], DATES[-1]]:
        cut_p = Panel(open=p.open.loc[:t], close=p.close.loc[:t], close_raw=p.close_raw.loc[:t],
                      dollar_volume=p.dollar_volume.loc[:t], rf_annual_pct=p.rf_annual_pct.loc[:t])
        cut = earnings_features(cut_p, _earn(), cut_p.close["S3"])
        for k in full:
            a, b = cut[k].loc[t], full[k].loc[t]
            assert np.allclose(a.fillna(-999), b.fillna(-999)), (k, t)


def test_forward_label_window_is_next_open_to_open():
    p = _panel()
    sectors = pd.Series("X", index=p.close.columns)
    elig = pd.DataFrame(True, index=DATES, columns=p.close.columns)
    raw, _ = forward_label(p, sectors, elig, horizon=5)
    t = 100
    exp = p.open.iloc[t + 6] / p.open.iloc[t + 1] - 1
    assert np.allclose(raw.iloc[t], exp)
    assert raw.iloc[-6:].isna().all().all()          # 最后 6 天没有完整未来窗口


# ---------------------------------------------------------------- 基本面（SEC）时点规则
from quant.features import fundamental_features as FF  # noqa: E402


def _facts():
    T = pd.Timestamp
    rows = []
    def add(concept, tag, start, end, val, filed, kind="flow"):
        rows.append(("S0", 1, concept, kind, tag, T(start) if start else pd.NaT, T(end), float(val), T(filed), "10-Q"))
    # 2014 财年：三个单季 + 全年（Q4 需推算 = 400 - 300 = 100）
    add("revenue", "Revenues", "2014-01-01", "2014-03-31", 100, "2014-05-01")
    add("revenue", "Revenues", "2014-04-01", "2014-06-30", 100, "2014-08-01")
    add("revenue", "Revenues", "2014-07-01", "2014-09-30", 100, "2014-11-01")
    add("revenue", "Revenues", "2014-01-01", "2014-12-31", 400, "2015-02-20")
    add("revenue", "Revenues", "2015-01-01", "2015-03-31", 150, "2015-05-01")
    # 重述：2015 年报里把 2014Q1 改成 999，必须忽略（当时市场看到的是 100）
    add("revenue", "Revenues", "2014-01-01", "2014-03-31", 999, "2016-02-20")
    for end, filed in [("2014-03-31", "2014-05-01"), ("2014-06-30", "2014-08-01"), ("2014-09-30", "2014-11-01"),
                       ("2014-12-31", "2015-02-20"), ("2015-03-31", "2015-05-01")]:
        add("assets", "Assets", None, end, 1000, filed, "instant")
    return pd.DataFrame(rows, columns=["ticker", "cik", "concept", "kind", "tag", "start", "end", "val", "filed", "form"])


def test_fundamentals_first_filed_and_q4_derivation():
    q = FF.quarterly_flows(FF.first_filed(_facts()), "revenue")
    assert q.loc[q["end"] == "2014-03-31", "val"].item() == 100          # 重述值被忽略
    q4 = q[q["end"] == "2014-12-31"]
    assert q4["val"].item() == 100 and q4["avail"].item() == pd.Timestamp("2015-02-20")
    t = FF.ttm(q)
    assert t.loc[t["end"] == "2014-12-31", "val"].item() == 400
    assert t.loc[t["end"] == "2015-03-31", "val"].item() == 450


def test_fundamentals_available_only_after_filing_and_no_lookahead():
    dates = pd.bdate_range("2014-01-01", "2016-06-30")
    px = pd.DataFrame({"S0": 50.0}, index=dates)
    mk = lambda d: Panel(open=px.loc[:d], close=px.loc[:d], close_raw=px.loc[:d], dollar_volume=px.loc[:d],
                         rf_annual_pct=pd.Series(0.0, index=dates).loc[:d])
    full = FF.daily_fundamentals(mk(dates[-1]), _facts())
    ag = full["asset_growth"]["S0"]
    # 2015Q1 资产同比 = 1000/1000 - 1 = 0；所用数据最晚 2015-05-01（周五）申报 → 下周一 2015-05-04 起可用
    assert ag.loc[:"2015-05-01"].isna().all()
    assert ag.loc["2015-05-04"] == pytest.approx(0.0)
    for t in [pd.Timestamp("2015-02-23"), pd.Timestamp("2015-05-04"), dates[-1]]:
        cut = FF.daily_fundamentals(mk(t), _facts())
        for k in full:
            assert np.allclose(cut[k].loc[t].fillna(-9), full[k].loc[t].fillna(-9)), (k, t)


def test_quarterly_flows_from_year_to_date_values():
    """现金流量表只给年初至今累计值：3 个月 30、6 个月 70、9 个月 120、全年 200 → 单季 30/40/50/80。"""
    T = pd.Timestamp
    rows = [("S0", 1, "cfo", "flow", "NetCashProvidedByUsedInOperatingActivities", T("2016-01-01"), T(e), v, T(fl), "10-Q")
            for e, v, fl in [("2016-03-31", 30, "2016-05-01"), ("2016-06-30", 70, "2016-08-01"),
                             ("2016-09-30", 120, "2016-11-01"), ("2016-12-31", 200, "2017-02-20")]]
    raw = pd.DataFrame(rows, columns=["ticker", "cik", "concept", "kind", "tag", "start", "end", "val", "filed", "form"])
    q = FF.quarterly_flows(FF.first_filed(raw), "cfo").set_index("end")
    assert q["val"].tolist() == [30, 40, 50, 80]
    assert q.loc["2016-06-30", "avail"] == T("2016-08-01")
    assert FF.ttm(q.reset_index())["val"].tolist() == [200]
