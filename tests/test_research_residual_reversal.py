"""residual_reversal 方向的测试：截断测试（无未来函数）+ 组合构建性质 + 留出期锁。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import residual_reversal as RR
from quant.research import residual_reversal_run as RUN

N, K = 400, 60
DATES = pd.bdate_range("2012-01-02", periods=N)
COLS = [f"S{i:02d}" for i in range(K)]
SECTORS = pd.Series([["Tech", "Fin", "Energy", "Health"][i % 4] for i in range(K)], index=COLS)
CHECK = [DATES[120], DATES[201], DATES[250], DATES[333], DATES[-1]]


def fake():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0003, 0.01, N)[:, None] + rng.normal(0, 0.015, (N, K))
    close = pd.DataFrame(50 * np.exp(np.cumsum(r, axis=0)), index=DATES, columns=COLS)
    close.iloc[:150, 3] = np.nan                       # 晚上市
    close.iloc[300:, 7] = np.nan                       # 退市
    close.iloc[200, 11] = np.nan                       # 偶尔缺一天
    member = pd.DataFrame(True, index=DATES, columns=COLS)
    member.iloc[:180, 5] = False                       # 后来才加入指数
    member.iloc[260:, 9] = False                       # 被剔除
    raw = close.copy()
    raw.iloc[:, 13] = raw.iloc[:, 13] / 20             # 低价股（< 5 美元会被排除）
    earn = pd.DataFrame({"ticker": [COLS[i % K] for i in range(0, 600, 7)],
                         "announce_date": [DATES[(i * 13) % N] for i in range(0, 600, 7)]})
    vix = pd.Series(20 + 8 * np.sin(np.arange(N) / 30), index=DATES)
    return close, raw, member, earn, vix


CFGS = dict(RUN.DEV_CONFIGS)
CFGS["只做多"] = RR.with_cfg(RUN.DEV_CONFIGS[RUN.FINAL], mode="long")
CFGS["只做多对冲"] = RR.with_cfg(RUN.DEV_CONFIGS[RUN.FINAL], mode="long_hedged")
CFGS["缓冲只做多对冲"] = RR.with_cfg(RUN.DEV_CONFIGS[RUN.FINAL], buffer_exit=0.3, mode="long_hedged")


@pytest.mark.parametrize("name", list(CFGS))
def test_no_lookahead(name):
    cfg = CFGS[name]
    close, raw, member, earn, vix = fake()
    full = RR.target_weights(close, raw, member, SECTORS, earn, cfg, vix)
    assert full.abs().sum().sum() > 0
    for t in CHECK:
        cut = RR.target_weights(close.loc[:t], raw.loc[:t], member, SECTORS,
                                earn[earn["announce_date"] <= t], cfg, vix.loc[:t])
        if t in full.index:
            a = cut.loc[t].reindex(full.columns).fillna(0.0)
            pd.testing.assert_series_equal(a, full.loc[t], check_names=False, atol=1e-12)
        else:
            assert t not in cut.index


def test_future_shock_does_not_change_past():
    close, raw, member, earn, vix = fake()
    cfg = RUN.DEV_CONFIGS[RUN.FINAL]
    base = RR.target_weights(close, raw, member, SECTORS, earn, cfg, vix)
    t = DATES[250]
    close2 = close.copy()
    close2.loc[close2.index > t] *= 1.5                 # 之后的价格大变
    alt = RR.target_weights(close2, raw, member, SECTORS, earn, cfg, vix)
    pd.testing.assert_frame_equal(base.loc[:t], alt.loc[:t])


def test_ls_book_is_sector_neutral_and_dollar_neutral():
    close, raw, member, earn, vix = fake()
    w = RR.target_weights(close, raw, member, SECTORS, earn, RUN.DEV_CONFIGS["A L5H5 q10 日调"], vix)
    w = w.loc[DATES[150]:]
    assert np.allclose(w.sum(axis=1), 0, atol=1e-12)
    for g in SECTORS.unique():
        assert np.allclose(w[SECTORS.index[SECTORS == g]].sum(axis=1), 0, atol=1e-12)
    assert (w.clip(lower=0).sum(axis=1) <= 0.5 + 1e-9).all()     # 重叠持有时同一只股票多空会互相抵消
    assert w.clip(lower=0).sum(axis=1).mean() > 0.4


def test_buffer_book_is_sector_neutral():
    close, raw, member, earn, vix = fake()
    w = RR.target_weights(close, raw, member, SECTORS, earn, RUN.DEV_CONFIGS["G L5 缓冲 q10/出30"], vix)
    w = w.loc[DATES[150]:]
    for g in SECTORS.unique():
        assert np.allclose(w[SECTORS.index[SECTORS == g]].sum(axis=1), 0, atol=1e-12)


def test_universe_excludes_nonmembers_lowprice_and_earnings():
    close, raw, member, earn, vix = fake()
    for name in ["A L5H5 q10 日调", "B L1H1 q10 日调"]:
        cfg = RUN.DEV_CONFIGS[name]
        w = RR.target_weights(close, raw, member, SECTORS, earn, cfg, vix)
        U = RR.universe(close, raw, member)
        resid = RR.residual_returns(close, U, SECTORS)
        blk = RR.earnings_block(earn, close.index, COLS, cfg.lookback)
        s = RR.signal(resid, U, cfg, blk)
        book = RR.daily_book(s.loc[w.index[0]:], SECTORS, cfg)
        assert (book["S13"] == 0).all()                    # 低价股
        assert (book.loc[:DATES[179], "S05"] == 0).all()   # 入指数前
        assert (book.loc[DATES[260]:, "S09"] == 0).all()   # 出指数后
        assert (book.where(blk.loc[book.index]) .fillna(0) == 0).all().all()   # 回看窗口内有财报


def test_earnings_used_only_next_day():
    dates = pd.bdate_range("2015-01-05", periods=20)
    earn = pd.DataFrame({"ticker": ["X"], "announce_date": [dates[5]]})
    b = RR.earnings_block(earn, dates, ["X"], 3)["X"]
    assert not b.iloc[:6].any() and b.iloc[6:10].all() and not b.iloc[10:].any()


def test_long_only_fully_invested():
    close, raw, member, earn, vix = fake()
    cfg = RR.with_cfg(RUN.DEV_CONFIGS[RUN.FINAL], mode="long_hedged")
    w = RR.target_weights(close, raw, member, SECTORS, earn, cfg, vix).loc[DATES[150]:]
    stocks = w.drop(columns="SPY")
    assert (stocks >= -1e-12).all().all()
    assert np.allclose(stocks.sum(axis=1), 1.0) and np.allclose(w["SPY"], -1.0)


def test_holdout_refuses_when_locked(tmp_path, monkeypatch):
    from quant.research import residual_reversal_holdout as H
    lock = tmp_path / "HOLDOUT_DONE.json"
    lock.write_text("{}")
    monkeypatch.setattr(RUN, "LOCK", lock)
    with pytest.raises(PermissionError):
        H.holdout()


def test_holdout_refuses_when_dev_gate_failed(tmp_path, monkeypatch):
    from quant.research import residual_reversal_holdout as H
    monkeypatch.setattr(RUN, "LOCK", tmp_path / "HOLDOUT_DONE.json")
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    (tmp_path / "dev_final.json").write_text('{"开发期门槛": {"通过": false, "定稿t值": 0.4, "门槛 2+0.1k": 3.2}}')
    with pytest.raises(PermissionError):
        H.holdout()
    assert not (tmp_path / "HOLDOUT_DONE.json").exists()
