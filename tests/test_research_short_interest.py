"""short_interest 方向的测试：截断测试（无未来函数）+ 公布滞后 + 组合性质 + 留出期锁。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import short_interest as S
from quant.research import short_interest_run as RUN

N, K = 420, 70
DATES = pd.bdate_range("2018-01-02", periods=N)
COLS = [f"S{i:02d}" for i in range(K)]
SECTORS = pd.Series([["Tech", "Fin", "Energy", "Health"][i % 4] for i in range(K)], index=COLS)
CHECK = [DATES[60], DATES[149], DATES[250], DATES[333], DATES[-1]]


def fake():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0003, 0.01, N)[:, None] + rng.normal(0, 0.015, (N, K))
    raw = pd.DataFrame(50 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=COLS)
    raw.iloc[:100, 3] = np.nan
    raw.iloc[300:, 7] = np.nan
    raw.iloc[:, 13] = raw.iloc[:, 13] / 20                       # 低价股
    vol = pd.DataFrame(rng.lognormal(14, 0.4, (N, K)), index=DATES, columns=COLS)
    dv = vol * raw
    member = pd.DataFrame(True, index=DATES, columns=COLS)
    member.iloc[:180, 5] = False
    member.iloc[260:, 9] = False
    # 半月结算日：15 日（或之前的工作日）与月末工作日
    settles = []
    for m in pd.period_range(DATES[0], DATES[-1], freq="M"):
        mid = pd.bdate_range(m.start_time, m.start_time + pd.Timedelta(days=14))[-1]
        end = pd.bdate_range(m.start_time, m.end_time)[-1]
        settles += [mid, end]
    rows = []
    for s in settles:
        if s > DATES[-1]:
            continue
        adv = vol.loc[:s].iloc[-20:].mean()
        si = adv * rng.lognormal(1.2, 0.6, K)
        rows.append(pd.DataFrame({"settle": s, "ticker": COLS, "si": si.values, "adv": adv.values}))
    si = pd.concat(rows, ignore_index=True)
    sv = pd.DataFrame({"date": np.repeat(DATES, K), "ticker": COLS * N,
                       "total_vol": (vol.values * 0.4).ravel()})
    sv["short_vol"] = sv["total_vol"] * rng.uniform(0.3, 0.6, len(sv))
    fund = pd.DataFrame({"ticker": COLS * 6, "concept": "shares", "tag": "EntityCommonStockSharesOutstanding",
                         "end": np.repeat(pd.date_range("2017-12-31", periods=6, freq="QE"), K),
                         "filed": np.repeat(pd.date_range("2018-02-10", periods=6, freq="91D"), K),
                         "val": rng.lognormal(19, 0.5, 6 * K)})
    return raw, dv, member, si, sv, fund


def run(cfg, raw, dv, member, si, sv, fund, t=None):
    if t is not None:
        raw, dv, member = raw.loc[:t], dv.loc[:t], member.loc[:t]
        si, sv, fund = si[si["settle"] <= t], sv[sv["date"] <= t], fund[fund["filed"] <= t]
    return S.target_weights(raw, dv, member, SECTORS, cfg, si=si, sv=sv, fund=fund)


CFGS = {n: c for n, (_, c) in RUN.DEV_CONFIGS.items()}
for _n, (_, _c) in list(RUN.DEV_CONFIGS.items()):
    CFGS[_n + " 剔除"] = S.with_cfg(_c, mode="exclude")
    CFGS[_n + " 最低"] = S.with_cfg(_c, mode="low")


@pytest.mark.parametrize("name", list(CFGS))
def test_no_lookahead(name):
    cfg = CFGS[name]
    data = fake()
    full = run(cfg, *data)
    assert full.abs().sum().sum() > 0
    hit = 0
    for t in list(CHECK) + list(full.index[::3]):
        cut = run(cfg, *data, t=t)
        if t in full.index:
            hit += 1
            a = cut.loc[t].reindex(full.columns).fillna(0.0)
            pd.testing.assert_series_equal(a, full.loc[t].fillna(0.0), check_names=False, atol=1e-12)
        else:
            assert t not in cut.index
    assert hit > 3


def test_future_shock_does_not_change_past():
    raw, dv, member, si, sv, fund = fake()
    cfg = CFGS["A DTC q20 半月"]
    base = run(cfg, raw, dv, member, si, sv, fund)
    t = DATES[250]
    si2 = si.copy()
    si2.loc[si2["settle"] > t, "si"] *= np.random.default_rng(9).uniform(0.1, 10, (si2["settle"] > t).sum())
    dv2 = dv.copy()
    dv2.loc[dv2.index > t] *= 3
    alt = run(cfg, raw, dv2, member, si2, sv, fund)
    pd.testing.assert_frame_equal(base.loc[:t], alt.loc[:t])


def test_publication_lag():
    """结算日 s 的数据最早在 s 之后第 8 个交易日成为信号（next_open 在第 9 天成交）。"""
    raw, dv, member, si, sv, fund = fake()
    w = run(CFGS["A DTC q20 半月"], raw, dv, member, si, sv, fund)
    settles = sorted(si["settle"].unique())
    for d in w.index:
        s = max(x for x in settles if x <= d)
        assert DATES.get_loc(d) - DATES.get_loc(DATES[DATES <= s][-1]) >= S.LAG


def test_svr_uses_previous_day_only():
    raw, dv, member, si, sv, fund = fake()
    cfg = CFGS["E SVR q20 月调"]
    base = run(cfg, raw, dv, member, si, sv, fund)
    d = base.index[5]
    sv2 = sv.copy()
    sv2.loc[sv2["date"] == d, "short_vol"] *= 0.01                # 信号日当天的数据不应影响当天信号
    alt = run(cfg, raw, dv, member, si, sv2, fund)
    pd.testing.assert_series_equal(base.loc[d], alt.loc[d])


def test_books():
    raw, dv, member, si, sv, fund = fake()
    w = run(CFGS["A DTC q20 半月"], raw, dv, member, si, sv, fund)
    assert np.allclose(w.clip(lower=0).sum(axis=1), 0.5) and np.allclose(w.clip(upper=0).sum(axis=1), -0.5)
    assert (w.loc[:, "S13"] == 0).all()                            # 低价股不交易
    assert (w.loc[w.index < DATES[180], "S05"] == 0).all()          # 非成分不交易
    ex = run(S.with_cfg(CFGS["A DTC q20 半月"], mode="exclude"), raw, dv, member, si, sv, fund)
    assert np.allclose(ex.sum(axis=1), 1.0) and (ex >= 0).all().all()
    # 剔除的正是多空组合里做空的那些
    common = ex.index.intersection(w.index)
    assert ((ex.loc[common] > 0) & (w.loc[common] < 0)).sum().sum() == 0


def test_timing_weights_causal():
    raw, dv, member, si, sv, fund = fake()
    vol = S.share_volume(dv, raw)
    full = S.timing_weights(S.aggregate_dtc(si, raw, vol, member))
    t = DATES[300]
    cut = S.timing_weights(S.aggregate_dtc(si[si["settle"] <= t], raw.loc[:t], vol.loc[:t], member.loc[:t]))
    pd.testing.assert_frame_equal(cut, full.loc[:t])


def test_holdout_refuses_when_locked(tmp_path, monkeypatch):
    from quant.research import short_interest_holdout as H
    lock = tmp_path / "HOLDOUT_DONE.json"
    lock.write_text("{}")
    monkeypatch.setattr(RUN, "LOCK", lock)
    with pytest.raises(PermissionError):
        H.holdout()


def test_holdout_refuses_without_gate(tmp_path, monkeypatch):
    from quant.research import short_interest_holdout as H
    monkeypatch.setattr(RUN, "LOCK", tmp_path / "HOLDOUT_DONE.json")
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    (tmp_path / "dev_final.json").write_text('{"H1: X": {"开发期门槛": {"通过": false, "定稿t值": 0.5, "门槛 2+0.1k": 2.4}}}',
                                             encoding="utf-8")
    with pytest.raises(PermissionError):
        H.holdout()
    assert not (tmp_path / "HOLDOUT_DONE.json").exists()
