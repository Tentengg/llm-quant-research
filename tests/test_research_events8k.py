"""events8k（SEC 8-K 事件）研究的测试：时点规则、时区换算、事件分类、截断测试（无未来函数）。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import events8k as E
from quant.research import events8k_data as D

CAL = pd.bdate_range("2018-01-02", "2018-12-31")
CAL = CAL[~CAL.isin(pd.to_datetime(["2018-01-15", "2018-02-19", "2018-03-30", "2018-05-28", "2018-07-04",
                                    "2018-09-03", "2018-11-22", "2018-12-05", "2018-12-25"]))]


def _sd(ts, fd=None):
    ts = pd.Series(pd.to_datetime(ts, format="mixed"))
    fd = pd.Series(pd.to_datetime(fd if fd is not None else ts.dt.normalize()))
    return E.signal_dates(ts, fd, CAL)


def test_signal_date_rules():
    s = _sd(["2018-03-06 09:30", "2018-03-06 15:59:59", "2018-03-06 16:00:00", "2018-03-06 17:45",
             "2018-03-09 16:30", "2018-03-10 11:00", "2018-03-29 20:00", "2018-03-06 06:00"])
    exp = pd.to_datetime(["2018-03-06", "2018-03-06", "2018-03-07", "2018-03-07",
                          "2018-03-12", "2018-03-12", "2018-04-02", "2018-03-06"])
    assert list(s) == list(exp)


def test_early_close_and_missing_timestamp():
    # 感恩节次日 13:00 收盘：14:00 接收 → 下一个交易日
    s = _sd(["2018-11-23 12:59", "2018-11-23 14:00", "2018-07-03 13:30"])
    assert list(s) == list(pd.to_datetime(["2018-11-23", "2018-11-26", "2018-07-05"]))
    # 缺少接收时刻 → 申报日之后的第一个交易日
    ts = pd.Series([pd.NaT])
    s = E.signal_dates(ts, pd.Series(pd.to_datetime(["2018-03-06"])), CAL)
    assert s.iloc[0] == pd.Timestamp("2018-03-07")
    # 超出日历 → NaT
    assert _sd(["2018-12-31 17:00"]).isna().all()


def test_utc_to_eastern_dst():
    s = pd.Series(["2015-07-21T20:30:58.000Z", "2015-01-27T21:31:00.000Z", "2006-08-04T01:52:48.000Z"])
    out = D.to_eastern(s)
    assert list(out) == list(pd.to_datetime(["2015-07-21 16:30:58", "2015-01-27 16:31:00", "2006-08-03 21:52:48"]))


def test_parse_company_merges_pages():
    blk = lambda acc, fd, at, form, items: {"accessionNumber": acc, "filingDate": fd, "acceptanceDateTime": at,
                                            "form": form, "items": items}
    sub = {"filings": {"recent": blk(["a1", "a2"], ["2019-01-02", "2019-02-01"],
                                     ["2019-01-02T21:00:00.000Z", "2019-02-01T14:00:00.000Z"],
                                     ["8-K", "NT 10-K"], ["2.02,9.01", ""]), "files": []}}
    page = blk(["a0", "a1"], ["2012-05-01", "2019-01-02"], ["2012-05-01T12:00:00.000Z", "2019-01-02T21:00:00.000Z"],
               ["8-K", "8-K"], ["5.02", "2.02,9.01"])
    df = D.parse_company(sub, [page])
    assert sorted(df["accession"]) == ["a0", "a1", "a2"]
    assert df.set_index("accession").loc["a0", "acceptance_ts"] == pd.Timestamp("2012-05-01 08:00")


def _fake_filings(seed=0, n=400):
    rng = np.random.default_rng(seed)
    tick = [f"S{i}" for i in range(20)]
    forms = rng.choice(["8-K", "8-K", "8-K", "8-K/A", "NT 10-Q", "NT 10-K"], n)
    items = rng.choice(["2.02,9.01", "5.02", "1.01,9.01", "4.02", "8.01", "3.01,9.01", "5.02,2.02", "4.01"], n)
    day = rng.integers(0, len(CAL) + 5, n)
    base = pd.to_datetime(np.array([CAL[min(d, len(CAL) - 1)] for d in day])) + pd.to_timedelta(
        np.where(day >= len(CAL), 3, 0), unit="D")
    ts = base + pd.to_timedelta(rng.integers(6 * 60, 22 * 60, n), unit="min")
    return pd.DataFrame({"ticker": rng.choice(tick, n), "cik": 1, "form": forms,
                         "accession": [f"x{i}" for i in range(n)], "filing_date": ts.normalize(),
                         "acceptance_ts": ts, "items": np.where(pd.Series(forms).str.startswith("NT"), "", items)})


def test_build_events_categories():
    f = pd.DataFrame({"ticker": ["A", "A", "A", "A", "B"], "cik": 1,
                      "form": ["8-K", "8-K", "8-K", "8-K", "NT 10-K"],
                      "accession": list("abcde"),
                      "filing_date": pd.to_datetime(["2018-03-01", "2018-03-02", "2018-03-05", "2018-04-20",
                                                     "2018-03-01"]),
                      "acceptance_ts": pd.to_datetime(["2018-03-01 08:00", "2018-03-02 17:00", "2018-03-05 10:00",
                                                       "2018-04-20 16:05", "2018-03-01 12:00"]),
                      "items": ["2.02,9.01", "5.02", "5.02,9.01", "2.02", ""]})
    ev = E.build_events(f, CAL)
    cats = ev.groupby("accession")["category"].apply(set)
    assert {"item_2.02", "8k_any"} <= cats["a"] and "item_5.02_ex202" not in cats["a"]
    assert {"item_5.02", "item_5.02_ex202", "fri_ah_8k"} <= cats["b"]          # 周五 17:00
    assert "burst_8k" in cats["c"] and "burst_8k" not in cats["b"]           # 之前 10 天内已有 2 份 8-K
    assert "offseason_8k" in cats["c"]                                        # 3/5 不在财报季
    assert "preannounce_202" in cats["d"]                                     # 距上一份 2.02 只有 50 天
    assert {"nt_10k", "nt_any"} <= cats["e"]
    assert ev.set_index("accession").loc["b", "signal_date"].iloc[0] == pd.Timestamp("2018-03-05")


def test_preannounce_uses_gap():
    f = pd.DataFrame({"ticker": ["A", "A"], "cik": 1, "form": ["8-K", "8-K"], "accession": ["a", "b"],
                      "filing_date": pd.to_datetime(["2018-01-25", "2018-03-01"]),
                      "acceptance_ts": pd.to_datetime(["2018-01-25 16:05", "2018-03-01 07:00"]),
                      "items": ["2.02", "2.02"]})
    cats = E.build_events(f, CAL).groupby("accession")["category"].apply(set)
    assert "preannounce_202" in cats["b"] and "preannounce_202" not in cats["a"]


SPECS = [
    E.SleeveSpec("short_nt", ("nt_any", "item_4.02"), -1, 20, 0.05, 0.5, "spy_beta", 0.05),
    E.SleeveSpec("long_502", ("item_5.02_ex202", "item_1.01"), +1, 5, 0.03, 0.4, "spy_beta"),
]


def _universe(seed=1):
    rng = np.random.default_rng(seed)
    cols = [f"S{i}" for i in range(20)]
    elig = pd.DataFrame(rng.random((len(CAL), 20)) > 0.15, index=CAL, columns=cols)
    beta = pd.DataFrame(rng.uniform(0.2, 2.8, (len(CAL), 20)), index=CAL, columns=cols)
    return elig, beta


@pytest.mark.parametrize("spec", SPECS)
def test_truncation_no_lookahead(spec):
    """用截至 t 的数据（t 收盘前接收的申报、t 及以前的日历/股票池/Beta）算出的仓位，与用全部数据算出的完全一致。"""
    fil = _fake_filings()
    elig, beta = _universe()
    full = E.sleeve_weights(E.build_events(fil, CAL), spec, elig, beta)
    assert (full.drop(columns="SPY") != 0).any().any()
    for t in [CAL[60], CAL[131], CAL[200], CAL[-1]]:
        cal_t = CAL[CAL <= t]
        known = fil[fil["acceptance_ts"] < t + pd.Timedelta(hours=16)]
        cut = E.sleeve_weights(E.build_events(known, cal_t), spec, elig.loc[:t], beta.loc[:t])
        a = full.loc[:t]
        a = a.loc[:, (a != 0).any(axis=0)]
        b = cut.reindex(columns=a.columns).fillna(0.0)
        pd.testing.assert_frame_equal(a, b, check_freq=False)
        # 截断后的结果里不该出现全额数据里在 t 之前从未持有的代码
        assert set(cut.columns[(cut != 0).any(axis=0)]) <= set(a.columns)


def test_holding_period_and_hedge():
    f = pd.DataFrame({"ticker": ["S1"], "cik": 1, "form": ["NT 10-K"], "accession": ["a"],
                      "filing_date": pd.to_datetime(["2018-03-06"]),
                      "acceptance_ts": pd.to_datetime(["2018-03-06 17:00"]), "items": [""]})
    elig = pd.DataFrame(True, index=CAL, columns=["S1", "S2"])
    beta = pd.DataFrame(1.5, index=CAL, columns=["S1", "S2"])
    spec = E.SleeveSpec("x", ("nt_10k",), -1, 3, 0.05, 1.0, "spy_beta")
    w = E.sleeve_weights(E.build_events(f, CAL), spec, elig, beta)
    held = w.index[w["S1"] != 0]
    assert list(held) == list(pd.to_datetime(["2018-03-07", "2018-03-08", "2018-03-09"]))
    assert np.allclose(w.loc[held, "S1"], -0.05) and np.allclose(w.loc[held, "SPY"], 0.075)
    # 信号日不在股票池内 → 不交易
    elig.loc["2018-03-07", "S1"] = False
    w2 = E.sleeve_weights(E.build_events(f, CAL), spec, elig, beta)
    assert "S1" not in w2.columns


def test_truncation_real_data():
    """真实数据上的截断测试：只用 t 收盘前接收的申报和 ≤t 的股票池/Beta，t 及以前的仓位与全量（≤2022）一致。"""
    from quant.data import storage
    if not (storage.exists("sec_filings") and storage.exists("p4_dataset")):
        pytest.skip("缺少 sec_filings / p4_dataset")
    from quant.research import events8k_run as R
    p, elig, beta, sectors, ev = R.load_all()
    fil = storage.load("sec_filings")
    fil = fil[fil["filing_date"] <= elig.index.max()]
    for spec in R.SLEEVES:
        full = E.sleeve_weights(ev, spec, elig, beta)
        for t in [pd.Timestamp("2016-06-30"), pd.Timestamp("2019-12-31")]:
            cal_t = elig.index[elig.index <= t]
            known = fil[fil["acceptance_ts"] < t + pd.Timedelta(hours=16)]
            cut = E.sleeve_weights(E.build_events(known, cal_t), spec, elig.loc[:t], beta.loc[:t])
            a = full.loc[:t]
            a = a.loc[:, (a != 0).any(axis=0)]
            pd.testing.assert_frame_equal(a, cut.reindex(columns=a.columns).fillna(0.0), check_freq=False)
