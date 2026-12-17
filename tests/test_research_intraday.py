"""日内/隔夜研究的截断（无未来数据）测试与收益口径测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.research import intraday as I

SYMS = ["SPY", "QQQ", "IWM"]


def _synthetic(n_days=40, seed=0):
    """合成分钟线（9:30–15:59，提前收盘日只到 12:59）+ 日线原始收盘 / 复权收盘（含一次除息）。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-11-01", periods=n_days)
    early = I.early_close_days(days)
    rows, close_raw = [], {}
    for sym in SYMS:
        px = 100.0
        cr = {}
        for d in days:
            end = 13 * 60 if d in early else 16 * 60
            mins = np.arange(9 * 60 + 30, end)
            if d == days[20]:
                px -= 1.0                                    # 除息日：开盘跳低 1 元（= 分红）
            path = px * np.exp(np.cumsum(rng.normal(0, 5e-4, len(mins))))
            for m, c in zip(mins, path):
                rows.append({"symbol": sym, "timestamp": d + pd.Timedelta(minutes=int(m)), "open": c, "close": c,
                             "volume": float(rng.integers(1000, 5000))})
            px = path[-1]
            cr[d] = px * (1 + rng.normal(0, 1e-4))          # 官方收盘与最后一根分钟线略有差异
        close_raw[sym] = pd.Series(cr)
    close_raw = pd.DataFrame(close_raw)
    f = pd.Series(1.0, index=days)
    f[days < days[20]] = 1 - 1.0 / close_raw["SPY"].iloc[19]     # 近似复权因子（三只用同一个，测试足够）
    adj = close_raw.mul(f, axis=0)
    return pd.DataFrame(rows), close_raw, adj, early


CFGS = [I.MomConfig(tuple(SYMS), flt, side, lookback=5) for flt in
        ["all", "highvol", "highvolume", "macro", "big", "agree12"] for side in ["ls", "long"]]


@pytest.mark.parametrize("t_idx", [10, 20, 33])
def test_h1_truncation(t_idx):
    """第 t 天的仓位只能用 t 天 15:30（提前收盘日 12:30）以前的分钟线和 t−1 及以前的日线。"""
    bars, cr, adj, early = _synthetic()
    days = cr.index
    t = days[t_idx]
    full = I.intraday_features(bars, cr, adj, early)
    entry = I.session_times(t, early)["entry"]
    bt = bars[(bars["timestamp"] < t) | ((bars["timestamp"].dt.normalize() == t) & (bars["timestamp"] < entry))]
    # t 当天的日线收盘价未知：原始与复权同时乱改（保持复权因子 = 事先已知的除息信息），t 之后全部删掉
    cr_t, adj_t = cr.loc[:t].copy(), adj.loc[:t].copy()
    cr_t.loc[t] *= 1.37
    adj_t.loc[t] *= 1.37
    tr = I.intraday_features(bt, cr_t, adj_t, early)
    for cfg in CFGS:
        a = I.mom_positions(full, cfg).loc[t]
        b = I.mom_positions(tr, cfg).loc[t]
        pd.testing.assert_series_equal(a, b, check_names=False)
    for col in ["r1", "r12", "vol1", "rv1", "r_mid"]:
        np.testing.assert_allclose(full.xs(t, level="date")[col], tr.xs(t, level="date")[col])


def test_h1_dividend_adjusted_prev_close():
    """除息日开盘跳低等于分红时，前收盘按复权因子折算后，隔夜收益应接近 0 而不是 −1%。"""
    bars, cr, adj, early = _synthetic()
    feat = I.intraday_features(bars, cr, adj, early)
    d = cr.index[20]
    r_on = feat.xs((d, "SPY"))["r_on"]
    assert abs(r_on) < 2e-3


def test_h1_returns_use_close_and_costs():
    bars, cr, adj, early = _synthetic()
    feat = I.intraday_features(bars, cr, adj, early)
    pos = I.mom_positions(feat, I.MomConfig(("SPY",), "all", "ls"))
    rf = pd.Series(0.0001, index=pos.index)
    r = I.mom_returns(feat, pos, rf, cost_bps=2.0)
    x = feat.xs("SPY", level="symbol")
    exp = 0.0001 + pos["SPY"] * x["r_last"] - 4e-4 * pos["SPY"].abs()
    np.testing.assert_allclose(r["net"], exp.reindex(r["net"].index))


def _real_panel():
    from quant.backtest.data import load_panel
    try:
        p = load_panel(SYMS + ["^VIX"], kind="etf")
    except Exception:  # noqa: BLE001
        pytest.skip("没有本地行情数据")
    return p.open.loc[:"2019-12-31"], p.close.loc[:"2019-12-31"]


H2_CFGS = [I.OnConfig({"SPY": 1.0}, m) for m in ["overnight", "vix_switch", "trend", "reversal"]] + \
          [I.OnConfig({s: 1 / 3 for s in SYMS}, "overnight")]


@pytest.mark.parametrize("t", ["2008-10-10", "2015-08-24", "2019-06-03"])
def test_h2_truncation(t):
    """on[t]（t−1 收盘进场）与 id[t]（t 开盘进场）只能用 t−1 收盘及以前的数据：乱改 t 及以后的行情，≤t 的仓位不变。"""
    o, c = _real_panel()
    t = pd.Timestamp(t)
    rng = np.random.default_rng(1)
    o2, c2 = o.copy(), c.copy()
    m = c2.index >= t
    c2.loc[m] *= rng.uniform(0.5, 1.5, size=c2.loc[m].shape)
    o2.loc[m] *= rng.uniform(0.5, 1.5, size=o2.loc[m].shape)
    for cfg in H2_CFGS:
        a = I.on_positions(c[SYMS], o[SYMS], cfg, c["^VIX"])
        b = I.on_positions(c2[SYMS], o2[SYMS], cfg, c2["^VIX"])
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x.loc[:t], y.loc[:t])


def test_h2_accounting():
    """买入持有（on=id=1）= 收盘到收盘、无换手；只持隔夜每天换手 2、没有 rf。"""
    o, c = _real_panel()
    o, c = o.loc["2018"], c.loc["2018"]
    ron, rid = I.on_id_returns(o[SYMS], c[SYMS])
    rf = pd.Series(1e-4, index=c.index)
    one = pd.DataFrame(1.0, index=c.index, columns=["SPY"])
    r = I.on_strategy_returns(one, one, ron, rid, rf, 2.0)
    cc = c["SPY"].pct_change()
    np.testing.assert_allclose(r["net"].iloc[1:], cc.iloc[1:], rtol=1e-9, atol=1e-12)
    assert r["turnover"].iloc[1:-1].abs().max() == 0
    r2 = I.on_strategy_returns(one, one * 0, ron, rid, rf, 2.0)
    np.testing.assert_allclose(r2["net"].iloc[1:-1], ron["SPY"].iloc[1:-1] - 4e-4)
