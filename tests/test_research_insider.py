"""insider 方向测试：截断测试（第 t 天仓位只用 FILING_DATE ≤ t 的申报）、例行分类无未来、清洗去重、留出期锁。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import insider as IN
from quant.research import insider_run as RUN

N, K = 500, 30
DATES = pd.bdate_range("2012-01-02", periods=N)
COLS = [f"S{i:02d}" for i in range(K)]
CHECK = [DATES[100], DATES[201], DATES[260], DATES[333], DATES[-1]]


def fake():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0003, 0.01, N)[:, None] + rng.normal(0, 0.015, (N, K))
    close = pd.DataFrame(40 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=COLS)
    close.iloc[:150, 3] = np.nan
    close.iloc[300:, 7] = np.nan
    spy = pd.Series(100 * np.exp(np.cumsum(r[:, 0] * 0 + rng.normal(0.0003, 0.01, N))), index=DATES)
    member = pd.DataFrame(True, index=DATES, columns=COLS)
    member.iloc[:180, 5] = False
    member.iloc[260:, 9] = False
    n_ev = 400
    # 申报日包括周末（映射到下一个交易日）
    fd = pd.to_datetime(rng.choice(pd.date_range(DATES[0], DATES[-1] + pd.Timedelta(days=5)), n_ev))
    ev = pd.DataFrame({"ticker": rng.choice(COLS + ["ZZZ"], n_ev), "owner_cik": rng.choice([f"O{i}" for i in range(25)], n_ev),
                       "filing_date": fd, "value": rng.choice([10_000, 30_000, 200_000], n_ev),
                       "is_od": rng.random(n_ev) < 0.9, "is_ceo_cfo": rng.random(n_ev) < 0.3,
                       "routine": rng.choice(["routine", "opportunistic", "unclassified"], n_ev)})
    return close, spy, member, ev


CFGS = dict(RUN.DEV_CONFIGS)
CFGS["只做多"] = IN.with_cfg(IN.Config(), mode="long")
CFGS["非例行"] = IN.with_cfg(IN.Config(), routine="non_routine")


@pytest.mark.parametrize("name", list(CFGS))
def test_no_lookahead(name):
    cfg = IN.with_cfg(CFGS[name], min_names=3)
    close, spy, member, ev = fake()
    full = IN.target_weights(ev, close, member, spy, cfg)
    assert full.drop(columns="SPY").abs().sum().sum() > 0
    ff = full.reindex(DATES).ffill()
    for t in CHECK:
        cut = IN.target_weights(ev[ev["filing_date"] <= t], close.loc[:t], member, spy.loc[:t], cfg)
        cf = cut.reindex(DATES[DATES <= t]).ffill()
        pd.testing.assert_series_equal(cf.loc[t].reindex(full.columns).fillna(0.0), ff.loc[t].fillna(0.0),
                                       check_names=False, atol=1e-12)
        assert (t in cut.index) == (t in full.index)


def test_filing_date_not_trade_date():
    """事件在申报日（而不是交易日）所在的信号行才进入；周末申报映射到下一个交易日。"""
    close, spy, member, _ = fake()
    sat = DATES[200] + pd.Timedelta(days=(5 - DATES[200].weekday()) % 7)   # 某个周六
    ev = pd.DataFrame({"ticker": ["S01"], "owner_cik": ["O1"], "filing_date": [sat], "value": [1e6],
                       "is_od": [True], "is_ceo_cfo": [True], "routine": ["opportunistic"]})
    h = IN.holdings(ev, DATES, COLS, member, close, IN.with_cfg(IN.Config(), hold=10))
    s = DATES.searchsorted(sat)
    assert not h["S01"].iloc[:s].any() and h["S01"].iloc[s:s + 10].all() and not h["S01"].iloc[s + 10:].any()


def test_routine_classification_uses_only_prior_filings():
    rows = []
    for y in (2010, 2011, 2012):
        rows.append(("A", "S", pd.Timestamp(f"{y}-03-10"), pd.Timestamp(f"{y}-03-12")))
        rows.append(("B", "S", pd.Timestamp(f"{y}-05-10"), pd.Timestamp(f"{y}-05-12")))
    rows += [("A", "P", pd.Timestamp("2013-03-05"), pd.Timestamp("2013-03-07")),   # 同月 → routine
             ("B", "P", pd.Timestamp("2013-03-05"), pd.Timestamp("2013-03-07")),   # 非同月 → opportunistic
             ("C", "P", pd.Timestamp("2013-03-05"), pd.Timestamp("2013-03-07"))]   # 无历史 → unclassified
    # 历史交易但申报日晚于事件（迟报）不能用
    rows += [("D", "S", pd.Timestamp(f"{y}-03-10"), pd.Timestamp("2013-06-01")) for y in (2010, 2011, 2012)]
    rows += [("D", "P", pd.Timestamp("2013-03-05"), pd.Timestamp("2013-03-07"))]
    tr = pd.DataFrame(rows, columns=["owner_cik", "trans_code", "trans_date", "filing_date"])
    c = IN.classify_routine(tr)
    p = tr["trans_code"] == "P"
    assert list(c[p]) == ["routine", "opportunistic", "unclassified", "unclassified"]


def test_clean_dedups_amendments():
    base = dict(document_type="4", filing_date=pd.Timestamp("2015-01-05"), trans_date=pd.Timestamp("2015-01-02"),
                security_title="Common Stock", trans_shares=1000.0, trans_pricepershare=20.0, trans_code="P",
                trans_acquired_disp_cd="A", issuercik="1", owner_cik="9", issuertradingsymbol="fb",
                relationship="Director", title="")
    amend = dict(base, document_type="4/A", filing_date=pd.Timestamp("2015-02-01"))
    pref = dict(base, security_title="Series A Preferred", trans_shares=5.0)
    late = dict(base, trans_date=pd.Timestamp("2014-01-01"), trans_shares=7.0)
    out = IN.clean_trades(pd.DataFrame([base, amend, pref, late]))
    assert len(out) == 1 and out["filing_date"].iloc[0] == pd.Timestamp("2015-01-05")
    assert out["ticker"].iloc[0] == "META" and out["value"].iloc[0] == 20_000


def test_holdout_refuses_without_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    monkeypatch.setattr(RUN, "LOCK", tmp_path / "HOLDOUT_DONE.json")
    with pytest.raises(PermissionError):
        RUN.holdout()
    (tmp_path / "dev_final.json").write_text('{"开发期门槛": {"通过": false, "定稿t值": 1.0, "门槛 2+0.1k": 2.8}}',
                                             encoding="utf-8")
    with pytest.raises(PermissionError):
        RUN.holdout()
    assert not (tmp_path / "HOLDOUT_DONE.json").exists()
    (tmp_path / "HOLDOUT_DONE.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        RUN.holdout()
