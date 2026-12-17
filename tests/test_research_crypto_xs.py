"""crypto_xs 测试：截断测试（无未来函数）+ 只做多 / 权重性质 + 回测记账。"""
import numpy as np
import pandas as pd
import pytest

from quant.research import crypto_xs as X

DAYS = pd.date_range("2016-01-01", periods=900, freq="D")
COINS = ["bitcoin"] + [f"c{i}" for i in range(24)]
WEEKS = pd.date_range("2016-01-03", DAYS[-1], freq="7D")


def fake(seed=0):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.001, 0.04, len(DAYS))
    r = mkt[:, None] * rng.uniform(0.5, 1.5, len(COINS)) + rng.normal(0, 0.05, (len(DAYS), len(COINS)))
    px = pd.DataFrame(np.exp(np.cumsum(r, axis=0)), index=DAYS, columns=COINS)
    px.iloc[:300, 5] = np.nan                    # 晚上市
    px.iloc[500:, 7] = np.nan                    # 中途消失（退市）
    px.iloc[400:405, 9] = np.nan                 # 中间缺数据
    # 排名：按"当时"价格水平随机扰动排序，模拟币池进出
    rank = {}
    for d in WEEKS:
        v = px.loc[:d].iloc[-1].dropna() * rng.uniform(0.5, 2, px.loc[:d].iloc[-1].dropna().size)
        rank[d] = v.rank(ascending=False)
    return px, pd.DataFrame(rank).T


CFGS = {
    "mom28": dict(N=15, L=28, k=3, side="mom"),
    "mom7_iv": dict(N=15, L=7, k=5, side="mom", weight="iv"),
    "rev7": dict(N=20, L=7, k=3, side="rev"),
    "mom84_m": dict(N=10, L=84, k=3, side="mom", rebal_weeks=4),
    "ew": dict(N=15, L=7, k=0, side="ew"),
    "mom28_f": dict(N=15, L=28, k=3, side="mom", filter="btc_ma200"),
    "mom28_tr": dict(N=20, L=28, k=3, side="mom", tradable={"bitcoin", "c1", "c2", "c3", "c7", "c9"}),
}


@pytest.mark.parametrize("name", list(CFGS))
def test_truncation(name):
    px, rank = fake()
    full = X.target_weights(px, rank, CFGS[name])
    assert full.to_numpy().sum() > 0
    for t in [WEEKS[60], WEEKS[71], WEEKS[72], WEEKS[100], WEEKS[-1]]:
        if t not in full.index:
            continue
        cut = X.target_weights(px.loc[:t], rank.loc[:t], CFGS[name])
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t].reindex(cut.columns), check_names=False, atol=1e-12)
        # 修改 t 之后的数据（价格、排名）不影响 t 的仓位
        px2, rank2 = px.copy(), rank.copy()
        px2.loc[px2.index > t] *= 3.0
        rank2.loc[rank2.index > t] = rank2.loc[rank2.index > t].iloc[:, ::-1].to_numpy()
        alt = X.target_weights(px2, rank2, CFGS[name])
        pd.testing.assert_series_equal(alt.loc[t], full.loc[t], check_names=False, atol=1e-12)


def test_long_only_and_sum():
    px, rank = fake(1)
    w = X.target_weights(px, rank, CFGS["mom28"])
    assert (w >= 0).all().all()
    s = w.sum(axis=1)
    assert ((s.round(9) == 1) | (s == 0)).all()
    assert (w.gt(0).sum(axis=1) <= 3).all()


def test_mom_picks_winners_rev_picks_losers():
    px, rank = fake(2)
    d = WEEKS[80]
    names = X.universe(rank, d, 15)
    names = [c for c in names if pd.notna(px.loc[d, c])]
    sc = (px.loc[d, names] / px.loc[d - pd.Timedelta(days=28), names] - 1).dropna()
    wm = X.target_weights(px.loc[:d], rank.loc[:d], CFGS["mom28"]).loc[d]
    assert wm[sc.idxmax()] > 0
    wr = X.target_weights(px.loc[:d], rank.loc[:d], dict(N=15, L=28, k=3, side="rev")).loc[d]
    assert wr[sc.idxmin()] > 0


def test_universe_respects_rank():
    px, rank = fake(3)
    w = X.target_weights(px, rank, dict(N=8, L=7, k=0, side="ew"))
    for d in w.index[50:60]:
        held = w.loc[d][w.loc[d] > 0].index
        assert (rank.loc[d, held] <= 8).all()


def test_simulate_accounting():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    px = pd.DataFrame({"a": [100, 110, 121, 121, 121, 121, 121, 121, 121, 121],
                       "b": [50] * 10}, index=idx, dtype=float)
    tw = pd.DataFrame({"a": [1.0], "b": [0.0]}, index=[idx[0]])
    res = X.simulate(tw, px, cost_bps=30)
    r = res["ret"]
    assert abs(r.iloc[0] + 0.003) < 1e-12                       # 买入成本 30bp
    assert abs(r.iloc[1] - 0.10) < 1e-12 and abs(r.iloc[2] - 0.10) < 1e-12
    res1 = X.simulate(tw, px, cost_bps=0, lag=1)                # 滞后一天成交：错过第一天涨幅
    assert abs((1 + res1["ret"]).prod() - 1.1) < 1e-12
